"""Unit tests (CPU; tiny random models; only the ~1 MB tiny-Qwen2 tokenizer is downloaded/cached).

    python -m pytest tests -q
"""
import os
import sys

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mlfrag import config as C  # noqa: E402
from mlfrag import data as D  # noqa: E402
from mlfrag import quant as Q  # noqa: E402
from mlfrag import stats as S  # noqa: E402


# ------------------------------------------------------------------ quantizers
def test_rtn_grid_and_error():
    torch.manual_seed(0)
    W = torch.randn(32, 256)
    for bits in (8, 4, 3):
        Wq = Q.rtn(W, bits, 128)
        G = Wq.reshape(32, 2, 128)
        for r in range(32):
            for g in range(2):
                assert len(torch.unique(G[r, g])) <= 2 ** bits
    e8, e4, e3 = [(Q.rtn(W, b, 128) - W).norm() for b in (8, 4, 3)]
    assert e8 < e4 < e3
    assert (Q.rtn(W, 4, 128) - W).norm() <= (Q.rtn(W, 4, -1) - W).norm()   # groups help


def test_nf4_values_on_code():
    torch.manual_seed(0)
    W = torch.randn(4, 64)
    Wq = Q.nf4(W, 64)
    for r in range(4):
        s = W[r].abs().max()
        normed = (Wq[r] / s).unsqueeze(1)
        assert torch.min((normed - Q.NF4_CODE.unsqueeze(0)).abs(), dim=1).values.max() < 1e-5


def test_gauss_matches_norm():
    W = torch.randn(16, 128)
    err = (Q.rtn(W, 4, 128) - W).norm()
    G = Q.gauss_like(W, err, 0, "x")
    assert torch.isclose((G - W).norm(), err, rtol=1e-4)
    assert torch.equal(G, Q.gauss_like(W, err, 0, "x"))          # deterministic
    assert not torch.equal(G, Q.gauss_like(W, err, 1, "x"))


def test_gptq_beats_rtn_on_its_objective():
    torch.manual_seed(0)
    W = torch.randn(32, 128)
    X = torch.randn(512, 128) @ torch.randn(128, 128) * 0.3      # correlated inputs
    H = X.t() @ X
    for bits in (4, 3):
        qr, qg = Q.rtn(W, bits, 64), Q.gptq(W, H, bits, 64)
        obj = lambda Wq: ((X @ (Wq - W).t()) ** 2).sum()  # noqa: E731
        assert obj(qg) < obj(qr)


# ------------------------------------------------------------------ data / config
def test_prompts_balanced_and_matched():
    items = D.build_prompts(["en", "fr", "zh"], ["translate", "antonym", "repeat"], n_per_pair=5, templates=(0, 1))
    tr = [i for i in items if i["task"] == "translate"]
    assert len(tr) == 3 * 2 * 5 * 2
    assert all(i["src"] != i["tgt"] for i in tr)
    rp = [i for i in items if i["task"] == "repeat"]
    assert all(i["src"] == i["tgt"] and i["src_word"] == i["answers"][0] for i in rp)
    # same concept sample for both templates
    c0 = sorted(i["concept"] for i in tr if i["template"] == 0)
    c1 = sorted(i["concept"] for i in tr if i["template"] == 1)
    assert c0 == c1
    assert len({i["id"] for i in items}) == len(items)
    for row in D.NOUNS + D.ANTONYMS:
        assert set(row) == set(D.LANGS)


def test_variants_of():
    assert "दरवाजा" in D.variants_of("दरवाज़ा", "hi")
    assert "ребенок" in D.variants_of("ребёнок", "ru")
    assert D.variants_of("fleur", "fr")[:2] == ["fleur", "Fleur"]


def test_variant_registry_and_expand():
    reg = C.variant_registry(26)
    names = C.expand_variants(["base", "int4_keep*", "int4"], 26)
    assert names[0] == "base" and "int4" in names and sum(n.startswith("int4_keep") for n in names) == 4
    bands = [reg[n]["keep_layers"] for n in names if n.startswith("int4_keep")]
    assert bands[0][0] == 0 and bands[-1][1] == 25


# ------------------------------------------------------------------ stats
def test_stats():
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 1.0, 400)
    c = np.repeat(np.arange(100), 4)
    m, lo, hi, n = S.cluster_mean_ci(v, c)
    assert lo < m < hi and n == 100 and lo < 1.0 < hi
    a = rng.normal(0, 1, 50)
    r = S.paired_concept_diff(a - 1.0, np.arange(50), a, np.arange(50))
    assert abs(r["diff"] + 1.0) < 1e-9 and r["p"] < 0.01
    r = S.paired_concept_diff(a, np.arange(50), a, np.arange(50))
    assert r["p"] > 0.5
    p = S.holm([0.01, 0.04, 0.03, np.nan])
    assert np.isnan(p[3]) and p[0] == pytest.approx(0.03) and p[1] >= p[2]


# ------------------------------------------------------------------ model-level (tiny random Gemma-2 / Llama)
@pytest.fixture(scope="module", params=["__tiny_gemma2__", "__tiny_llama__"])
def tiny(request):
    from mlfrag import modeling as Mo
    cfg = C.make_config("cpu_smoke", {"model": request.param})
    model, tok, device, dtype = Mo.load(cfg)
    return model, tok, device


def _enc_items(tok, n=6):
    from mlfrag import modeling as Mo
    items = D.build_prompts(["en", "fr", "zh"], ["translate"], n_per_pair=1)[:n]
    return [Mo.encode_item(tok, it) for it in items]


def test_encode_items(tiny):
    model, tok, _ = tiny
    for it in _enc_items(tok):
        assert it["tgt_ids"] and it["input_ids"]
        assert it["en_ids"]


def test_lens_last_layer_equals_model_output(tiny):
    from mlfrag import modeling as Mo
    model, tok, device = tiny
    items = _enc_items(tok)
    for _, chunk, enc in Mo.batches(items, 3, tok.pad_token_id, device):
        with Mo.Capture(model, ("resid",), last_only=True) as cap:
            logits = model(**enc).logits[:, -1, :]
        lp_model = torch.log_softmax(logits.float(), -1)
        lp_lens = Mo.lens_logprobs(model, cap.store[("resid", Mo.n_layers(model) - 1)])
        assert torch.allclose(lp_model, lp_lens, atol=1e-4)


def test_left_padding_invariance(tiny):
    from mlfrag import modeling as Mo
    model, tok, device = tiny
    items = _enc_items(tok)
    single = []
    for it in items:
        for _, _, enc in Mo.batches([it], 1, tok.pad_token_id, device):
            single.append(model(**enc).logits[0, -1])
    for i0, chunk, enc in Mo.batches(items, len(items), tok.pad_token_id, device):
        batched = model(**enc).logits[:, -1]
    for j in range(len(items)):
        assert torch.allclose(single[j], batched[j], atol=1e-3)


def test_weightbank_roundtrip_and_keep(tiny):
    model, tok, _ = tiny
    bank = Q.WeightBank(model)
    reg = C.variant_registry(4)
    k0 = next(iter(bank.lin))
    w_ref = bank.lin[k0]["module"].weight.detach().clone()
    bank.apply(reg["int4"])
    assert not torch.equal(bank.lin[k0]["module"].weight, w_ref)
    bank.restore()
    assert torch.equal(bank.lin[k0]["module"].weight, w_ref)
    bank.apply(reg["int4_keep0-0"])
    for k, info in bank.lin.items():
        same = torch.equal(info["module"].weight.cpu(), bank.ref[k])
        assert same == (info["layer"] == 0)
    bank.apply(reg["int4_attn"])
    for k, info in bank.lin.items():
        assert torch.equal(info["module"].weight.cpu(), bank.ref[k]) == (info["component"] == "mlp")
    bank.restore()


def test_patching_full_restore(tiny):
    from mlfrag import patching as P
    model, tok, device = tiny
    items = _enc_items(tok)
    bank = Q.WeightBank(model)
    spec = C.variant_registry(4)["int3"]
    res = P.run(model, tok, bank, spec, items, device, 3, kinds=("resid", "attn", "mlp"), log=lambda *a: None)
    assert np.allclose(res["m_resid"][:, -1], res["m_ref"], atol=1e-4)    # restoring the final residual = reference
    assert not np.allclose(res["m_q"], res["m_ref"], atol=1e-6)            # INT3 actually changed something
    assert torch.equal(bank.lin[next(iter(bank.lin))]["module"].weight.cpu(), bank.ref[next(iter(bank.lin))])
