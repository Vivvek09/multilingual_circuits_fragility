"""Simulated weight-only quantization on HuggingFace decoder layers (quantize -> dequantize in place).

Only the linear projections inside decoder layers are quantized (q/k/v/o, gate/up/down); embeddings,
the unembedding and norms stay in full precision (standard weight-only practice). The quantizers act on the
``nn.Linear`` layout ``[out_features, in_features]`` with groups along the input dim, like GPTQ / bitsandbytes.
Simulation isolates weight rounding from kernel numerics and keeps every hook working; the write-up must say
that real INT kernels can add further (activation/accumulation) error.
"""
from __future__ import annotations

import hashlib

import torch

NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0])


# ------------------------------------------------------------------ elementary quantizers ([out, in], fp32)
def _grid(bits):
    qmax = 2 ** (bits - 1) - 1
    return -qmax - 1, qmax


def quant_sym(x, scale, bits):
    lo, hi = _grid(bits)
    return torch.clamp(torch.round(x / scale), lo, hi) * scale


def sym_scale(x, bits):
    _, hi = _grid(bits)
    return (x.abs().amax(dim=-1, keepdim=True) / hi).clamp(min=1e-10)


def rtn(L, bits, group=128):
    """Round-to-nearest, symmetric absmax, per output channel (group<=0) or per group of input columns."""
    out_f, in_f = L.shape
    if group is None or group <= 0 or group >= in_f:
        return quant_sym(L, sym_scale(L, bits), bits)
    pad = (-in_f) % group
    Lp = torch.nn.functional.pad(L, (0, pad)) if pad else L
    G = Lp.reshape(out_f, -1, group)
    return quant_sym(G, sym_scale(G, bits), bits).reshape(out_f, -1)[:, :in_f]


def nf4(L, blocksize=64):
    """bitsandbytes-style NF4 (no double quant): row-major blocks of 64, absmax, nearest code."""
    flat = L.reshape(-1)
    n = flat.numel()
    pad = (-n) % blocksize
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    B = flat.reshape(-1, blocksize)
    absmax = B.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    code = NF4_CODE.to(L.device, L.dtype)
    idx = torch.bucketize(B / absmax, (code[1:] + code[:-1]) / 2)
    return (code[idx] * absmax).reshape(-1)[:n].reshape(L.shape)


def gauss_like(L, ref_err_norm, seed, name):
    """Unstructured control: W + N(0, s^2) with ||noise||_F equal to the reference quantization error norm."""
    h = int(hashlib.md5(f"{seed}:{name}".encode()).hexdigest()[:8], 16)
    g = torch.Generator(device="cpu").manual_seed(h)
    noise = torch.randn(L.shape, generator=g, dtype=torch.float32).to(L.device)
    return L + noise * (ref_err_norm / noise.norm().clamp(min=1e-12))


def gptq(L, H, bits, group=128, damp=0.01, blocksize=128):
    """GPTQ (Frantar et al. 2022) on the same symmetric grid as ``rtn``; H = sum x x^T of the layer input."""
    W = L.clone().float()
    H = H.clone().float()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    d = damp * torch.mean(torch.diag(H))
    eye = torch.eye(cols, device=H.device)
    for attempt in range(5):
        try:
            Hinv = torch.linalg.cholesky(H + d * (10 ** attempt) * eye)
            Hinv = torch.cholesky_inverse(Hinv)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except Exception:
            continue
    else:
        return rtn(L, bits, group)
    Q = torch.zeros_like(W)
    per_channel = group is None or group <= 0 or group >= cols
    scale = sym_scale(W, bits) if per_channel else None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if not per_channel and col % group == 0:
                g_end = min(col + group, cols)
                cur = torch.cat([W1[:, i:], W[:, i2:g_end]], dim=1) if g_end > i2 else W1[:, i:i + (g_end - col)]
                scale = sym_scale(cur, bits)
            w = W1[:, i]
            q = quant_sym(w.unsqueeze(1), scale, bits).squeeze(1)
            Q1[:, i] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


# ------------------------------------------------------------------ model-level helpers
def decoder_layers(model):
    for path in ("model.layers", "model.model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise AttributeError("cannot find decoder layers")


def quantizable_linears(model) -> dict:
    """name -> dict(layer, component, module) for every nn.Linear inside a decoder layer."""
    out = {}
    for li, layer in enumerate(decoder_layers(model)):
        for name, mod in layer.named_modules():
            if isinstance(mod, torch.nn.Linear):
                comp = "attn" if ("attn" in name or "attention" in name) else "mlp"
                out[f"layers.{li}.{name}"] = dict(layer=li, component=comp, module=mod, short=name)
    return out


def in_scope(info, spec):
    if spec.get("scope", "all") not in ("all", info["component"]):
        return False
    kl = spec.get("keep_layers")
    if kl and kl[0] <= info["layer"] <= kl[1]:
        return False
    return True


class WeightBank:
    """Holds the reference weights on CPU and writes any variant into the live model."""

    def __init__(self, model):
        self.model = model
        self.lin = quantizable_linears(model)
        self.ref = {k: v["module"].weight.detach().to("cpu", copy=True) for k, v in self.lin.items()}
        self.current = "base"

    @torch.no_grad()
    def restore(self):
        for k, v in self.lin.items():
            v["module"].weight.copy_(self.ref[k].to(v["module"].weight.device))
        self.current = "base"

    @torch.no_grad()
    def apply(self, spec: dict, calib_fn=None, log=print):
        """Write variant ``spec`` (see config.V) into the model, starting from the reference weights."""
        self.restore()
        kind = spec["kind"]
        if kind == "base":
            return
        if kind == "gptq":   # computed in place (not cached: a cache would cost one model copy of RAM)
            self._run_gptq(spec, calib_fn, log)
            self.current = spec["name"]
            return
        for k, info in self.lin.items():
            if not in_scope(info, spec):
                continue
            m = info["module"]
            W = m.weight.detach().float()
            if kind == "rtn":
                Q = rtn(W, spec["bits"], spec["group"])
            elif kind == "nf4":
                Q = nf4(W, spec["group"])
            elif kind == "gauss":
                err = (rtn(W, spec["bits"], 128) - W).norm()
                Q = gauss_like(W, err, spec["seed"], k)
            else:
                raise ValueError(kind)
            m.weight.copy_(Q.to(m.weight.dtype))
        self.current = spec["name"]

    @torch.no_grad()
    def _run_gptq(self, spec, calib_fn, log):
        """Sequential GPTQ: layer i is calibrated on inputs produced by the already-quantized layers < i."""
        assert calib_fn is not None, "GPTQ needs calibration batches"
        batches = calib_fn(spec.get("calib", "en"))
        layers = decoder_layers(self.model)
        dev = next(self.model.parameters()).device

        class _Stop(Exception):
            pass

        for li, layer in enumerate(layers):
            names = [k for k, v in self.lin.items() if v["layer"] == li and in_scope(v, spec)]
            if not names:
                continue
            H = {}
            hooks = []

            def mk(k):
                def hook(mod, inp, out):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                    H[k] = H.get(k, 0) + x.t() @ x
                return hook

            for k in names:
                hooks.append(self.lin[k]["module"].register_forward_hook(mk(k)))

            def stop(mod, inp, out):
                raise _Stop()

            hooks.append(layer.register_forward_hook(stop))
            try:
                for b in batches:
                    try:
                        self.model(input_ids=b.to(dev))
                    except _Stop:
                        pass
            finally:
                for h in hooks:
                    h.remove()
            for k in names:
                m = self.lin[k]["module"]
                Q = gptq(m.weight.detach().float(), H[k], spec["bits"], spec["group"], damp=spec.get("damp", 0.01))
                m.weight.copy_(Q.to(m.weight.dtype))       # sequential: later layers see quantized inputs
            if (li + 1) % 5 == 0 or li + 1 == len(layers):
                log(f"[gptq:{spec['name']}] layer {li + 1}/{len(layers)} done")
