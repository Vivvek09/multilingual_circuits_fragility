"""Model loading, answer-token resolution, logit lens and activation hooks (HuggingFace models)."""
from __future__ import annotations

import os

import torch

from .quant import decoder_layers

TINY_TOKENIZER = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"   # multilingual BPE, ~1 MB, cached for tests


# ------------------------------------------------------------------ loading
def pick_dtype(name: str, device: str):
    if name != "auto":
        return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]
    if device.startswith("cuda") and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float32           # T4/P100/CPU: fp32 (fp16 overflows Gemma-2's residual stream)


def load(cfg: dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_dtype(cfg["dtype"], device)
    token = os.environ.get("HF_TOKEN")
    name = cfg["model"]
    if name.startswith("__tiny"):
        tok = AutoTokenizer.from_pretrained(TINY_TOKENIZER)
        model = tiny_model(name, len(tok)).to(dtype)
    else:
        tok = AutoTokenizer.from_pretrained(name, token=token)
        kw = dict(torch_dtype=dtype, token=token)
        if "gemma" in name.lower():
            kw["attn_implementation"] = "eager"     # Gemma-2 attention soft-capping needs eager attention
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok, device, dtype


def tiny_model(name: str, vocab: int):
    torch.manual_seed(0)
    if name == "__tiny_gemma2__":
        from transformers import Gemma2Config, Gemma2ForCausalLM
        c = Gemma2Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                         final_logit_softcapping=30.0, attn_logit_softcapping=50.0, sliding_window=64,
                         query_pre_attn_scalar=16, pad_token_id=0, bos_token_id=1, eos_token_id=2)
        c._attn_implementation = "eager"
        return Gemma2ForCausalLM(c)
    if name == "__tiny_llama__":
        from transformers import LlamaConfig, LlamaForCausalLM
        c = LlamaConfig(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
        return LlamaForCausalLM(c)
    raise ValueError(name)


def final_norm(model):
    for path in ("model.norm", "model.model.norm", "transformer.ln_f"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise AttributeError("final norm not found")


def n_layers(model):
    return len(decoder_layers(model))


# ------------------------------------------------------------------ answer tokens
def _ids(tok, text):
    return tok(text, add_special_tokens=True)["input_ids"]


def _first_answer_token(tok, prompt_ids, prompt, word, sep=" "):
    """Tokens that follow the prompt when the text continues with sep + word.
    Returns (n_ws, first_token, all_answer_tokens): n_ws=1 when the tokenizer emits a bare whitespace token
    first (e.g. SentencePiece before CJK), in which case that token is moved into the prompt."""
    full = _ids(tok, prompt + sep + word)
    if full[: len(prompt_ids)] == prompt_ids:
        extra = full[len(prompt_ids):]
    else:  # boundary merge: fall back to the stand-alone tokenisation
        extra = tok(sep + word, add_special_tokens=False)["input_ids"]
    if not extra:
        return 0, None, []
    if tok.decode(extra[:1]).strip() == "" and len(extra) > 1:
        return 1, extra[1], extra[1:]
    return 0, extra[0], extra


def _partial(tok, t):
    return t is None or "�" in tok.decode([t])


def encode_item(tok, item: dict) -> dict:
    """Adds input_ids, target-token sets and tokenization covariates to an item (in place).
    The answer normally follows the prompt after one space. If that makes the first answer token a partial
    UTF-8 byte (byte-level BPE before CJK), the answer is attached without the space instead; items whose first
    token is still partial are flagged ``partial_first`` and excluded by the analysis."""
    prompt = item["prompt"]
    p_ids = _ids(tok, prompt)
    canon = item["answers"][0]
    sep = " "
    n_ws, first, toks = _first_answer_token(tok, p_ids, prompt, canon, sep)
    if _partial(tok, first):
        n2, f2, t2 = _first_answer_token(tok, p_ids, prompt, canon, "")
        if not _partial(tok, f2):
            sep, n_ws, first, toks = "", n2, f2, t2
    ids = p_ids + (_ids(tok, prompt + sep + canon)[len(p_ids):len(p_ids) + 1] if n_ws else [])

    def first_tokens(words):
        out = set()
        for w in words:
            nw, f, _ = _first_answer_token(tok, p_ids, prompt, w, sep)
            if n_ws and not nw:     # prompt already ends in whitespace: use the word without a leading space
                f = (tok(w, add_special_tokens=False)["input_ids"] or [None])[0]
            if f is not None:
                out.add(int(f))
        return sorted(out)

    tgt = first_tokens(item["answers"])
    en = first_tokens([item["answer_en"], item["answer_en"].capitalize()])
    src = first_tokens([item["src_word"]])
    item.update(
        input_ids=ids,
        tgt_ids=tgt,
        en_ids=en,
        answer_sep=sep,
        partial_first=_partial(tok, first),
        en_overlap=bool(set(tgt) & set(en)),
        copy_overlap=bool(set(tgt) & set(src)) and item["task"] != "repeat",
        ans_n_tokens=len(toks),
        ans_chars=len(canon),
        ans_chars_per_token=len(canon) / max(1, len(toks)),
        src_n_tokens=len(tok(item["src_word"], add_special_tokens=False)["input_ids"]),
        prompt_n_tokens=len(ids),
        ws_token=bool(n_ws),
    )
    return item


# ------------------------------------------------------------------ batching
def batches(items, batch_size, pad_id, device):
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        L = max(len(it["input_ids"]) for it in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, it in enumerate(chunk):
            n = len(it["input_ids"])
            ids[j, L - n:] = torch.tensor(it["input_ids"])
            att[j, L - n:] = 1
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        yield i, chunk, dict(input_ids=ids.to(device), attention_mask=att.to(device), position_ids=pos.to(device))


# ------------------------------------------------------------------ lens
def lens_logprobs(model, h):
    """Logit lens: final norm -> unembedding -> (Gemma-2) final soft-cap -> log-softmax. h: [B, d]."""
    x = final_norm(model)(h)
    logits = model.lm_head(x).float()
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return torch.log_softmax(logits, dim=-1)


def _out_tensor(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, new):
    if isinstance(out, tuple):
        return (new,) + tuple(out[1:])
    return new


def module_for(model, kind, li):
    layer = decoder_layers(model)[li]
    if kind == "resid":
        return layer
    if kind == "attn":
        for n in ("self_attn", "attention", "attn"):
            if hasattr(layer, n):
                return getattr(layer, n)
    if kind == "mlp":
        for n in ("mlp", "feed_forward"):
            if hasattr(layer, n):
                return getattr(layer, n)
    raise AttributeError(f"{kind} module not found in layer {li}")


class Capture:
    """Records the output of each decoder layer (residual stream after the layer).
    last_only=True keeps only the final position (for the lens); otherwise keeps [B, T, d] (for patching)."""

    def __init__(self, model, kinds=("resid",), last_only=True, to_cpu=False):
        self.model, self.kinds, self.last_only, self.to_cpu = model, kinds, last_only, to_cpu
        self.store = {}
        self.hooks = []

    def __enter__(self):
        for kind in self.kinds:
            for li in range(n_layers(self.model)):
                self.hooks.append(module_for(self.model, kind, li).register_forward_hook(self._mk(kind, li)))
        return self

    def _mk(self, kind, li):
        def hook(mod, inp, out):
            t = _out_tensor(out).detach()
            t = t[:, -1, :] if self.last_only else t
            self.store[(kind, li)] = t.to("cpu") if self.to_cpu else t
        return hook

    def __exit__(self, *a):
        for h in self.hooks:
            h.remove()


class Patch:
    """Replaces the output of one module (all positions) with a cached tensor during the forward pass."""

    def __init__(self, model, kind, li, value):
        self.mod = module_for(model, kind, li)
        self.value = value

    def __enter__(self):
        def hook(mod, inp, out):
            v = self.value.to(_out_tensor(out).device, _out_tensor(out).dtype)
            return _replace(out, v)
        self.h = self.mod.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


# ------------------------------------------------------------------ GPTQ calibration text
_FALLBACK = {
    "en": "The river flows through the old city and the market opens early in the morning. ",
    "fr": "La rivière traverse la vieille ville et le marché ouvre tôt le matin. ",
    "de": "Der Fluss fließt durch die alte Stadt und der Markt öffnet früh am Morgen. ",
    "es": "El río atraviesa la ciudad vieja y el mercado abre temprano por la mañana. ",
    "ru": "Река течёт через старый город, и рынок открывается рано утром. ",
    "hi": "नदी पुराने शहर से होकर बहती है और बाज़ार सुबह जल्दी खुलता है। ",
    "zh": "河流穿过老城，市场在清晨很早就开门。",
    "ja": "川は古い町を流れ、市場は朝早く開く。",
}


def calibration_text(lang: str, n_chars: int) -> str:
    """Wikipedia text for GPTQ calibration (en: wikitext-2). Falls back to a built-in sentence when offline;
    the fallback is logged because it makes GPTQ much weaker."""
    try:
        from datasets import load_dataset
        if lang == "en":
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
            text = "\n\n".join(t for t in ds["text"] if t.strip())
        else:
            ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
            parts, n = [], 0
            for row in ds:
                parts.append(row["text"])
                n += len(row["text"])
                if n > n_chars:
                    break
            text = "\n\n".join(parts)
        return text[: n_chars * 2]
    except Exception as e:
        print(f"[calib] {lang}: dataset unavailable ({type(e).__name__}); using built-in fallback text", flush=True)
        return _FALLBACK.get(lang, _FALLBACK["en"]) * max(1, n_chars // 60)


def make_calib_fn(tok, cfg, langs):
    def fn(which):
        n, L = cfg["gptq_nsamples"], cfg["gptq_seqlen"]
        use = ["en"] if which == "en" else list(dict.fromkeys(["en"] + list(langs)))
        per = max(1, n // len(use))
        g = torch.Generator().manual_seed(cfg["seed"])
        out = []
        for lang in use:
            ids = tok(calibration_text(lang, per * L * 6), return_tensors="pt",
                      add_special_tokens=False)["input_ids"][0]
            for _ in range(per):
                s = int(torch.randint(0, max(1, len(ids) - L), (1,), generator=g))
                chunk = ids[s:s + L - 1]
                if tok.bos_token_id is not None:
                    chunk = torch.cat([torch.tensor([tok.bos_token_id]), chunk])
                out.append(chunk)
        m = min(len(c) for c in out)
        return [torch.stack([c[:m] for c in out[i:i + 8]]) for i in range(0, len(out), 8)]
    return fn
