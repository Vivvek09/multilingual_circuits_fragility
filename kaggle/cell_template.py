# =====================================================================================================
#  MULTILINGUAL QUANTIZATION FRAGILITY — complete project in ONE Kaggle cell
#  Settings: Accelerator = GPU T4 x2 (or P100), Internet = ON, secret HF_TOKEN (account accepted Gemma-2 licence)
# =====================================================================================================
#  1. installs deps            4. smoke run on real Gemma (~15-20 min, tiny sizes, all stages)
#  2. reads HF_TOKEN           5. main run (resumable; stops starting new variants near the session limit)
#  3. writes package + tests   6. shows report.md + figures, zips results for download
#
#  GENERATED FILE: edit only SETTINGS. To change code, edit multilingual_fragility/mlfrag/*.py and run
#  `python build_kaggle_cell.py`.
# =====================================================================================================

# ----------------------------------------- SETTINGS (edit here) -------------------------------------
PRESET          = "course"       # "course" | "kaggle_smoke" | "full" (8 languages) | "qwen3" | "llama"
RUN_SMOKE_FIRST = True
SESSION_HOURS   = 11.0           # Kaggle sessions stop at 12 h
OUT             = "/kaggle/working/mlf_out"
SMOKE_OUT       = "/kaggle/working/mlf_smoke"
RESUME_FROM     = ""             # e.g. "/kaggle/input/<your-dataset>/mlf_out" to continue a previous session
OVERRIDES       = {}             # any config key, e.g. {"n_per_pair": 40, "variants": ["base", "int8", "int4"]}
# -----------------------------------------------------------------------------------------------------

import glob, json, os, shutil, subprocess, sys, time
T0 = time.time()
for k, v in dict(USE_TF="0", USE_FLAX="0", TF_CPP_MIN_LOG_LEVEL="3", TOKENIZERS_PARALLELISM="false").items():
    os.environ[k] = v
SRC = "/kaggle/working/mlfrag_src"


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode:
        raise RuntimeError(f"failed ({r.returncode}): {cmd}")
    return r.returncode


def stream(cmd, cwd=SRC):
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "warn" in line.lower() and "FAILED" not in line:
            continue
        print(line, end="", flush=True)
    return p.wait()


# ---------------------------------------------------------------- 1. install
sh(f"{sys.executable} -m pip install -q 'transformers>=4.51' statsmodels datasets pytest")

# ---------------------------------------------------------------- 2. token
if not os.environ.get("HF_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("could not read HF_TOKEN secret:", e)
assert os.environ.get("HF_TOKEN"), "Add a Kaggle secret HF_TOKEN (Add-ons -> Secrets) for an account that accepted the Gemma-2 licence."
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

# ---------------------------------------------------------------- 3. package
FILES = __FILES__
for rel, content in FILES.items():
    path = os.path.join(SRC, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
print(f"wrote {len(FILES)} files to {SRC}")
sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv", check=False)
import torch
assert torch.cuda.is_available(), "No GPU: set Accelerator = GPU in the notebook settings."
print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0), "| bf16 native:",
      torch.cuda.get_device_capability()[0] >= 8)
assert stream([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-x"]) == 0, "unit tests failed"

if RESUME_FROM and os.path.exists(RESUME_FROM) and not os.path.exists(OUT):
    shutil.copytree(RESUME_FROM, OUT)
    print("resumed from", RESUME_FROM)


def failures(out):
    lf = os.path.join(out, "logs", "run.log")
    return [l for l in open(lf, errors="replace")] if os.path.exists(lf) else []


# ---------------------------------------------------------------- 4. smoke
if RUN_SMOKE_FIRST and PRESET != "kaggle_smoke" and not os.path.exists(os.path.join(OUT, "config.json")):
    ts = time.time()
    code = stream([sys.executable, "-m", "mlfrag.run", "--preset", "kaggle_smoke", "--out", SMOKE_OUT,
                   "--overrides", json.dumps({k: v for k, v in OVERRIDES.items() if k in ("model", "dtype")})])
    bad = [l for l in failures(SMOKE_OUT) if "FAILED" in l]
    print(f"\nSMOKE finished in {(time.time() - ts) / 60:.1f} min, exit={code}, failures={len(bad)}")
    assert os.path.exists(os.path.join(SMOKE_OUT, "results", "report.md")), "smoke run produced no report; read the log above"

# ---------------------------------------------------------------- 5. main run
hours_left = SESSION_HOURS - (time.time() - T0) / 3600 - 0.4
code = stream([sys.executable, "-m", "mlfrag.run", "--preset", PRESET, "--out", OUT,
               "--overrides", json.dumps(OVERRIDES), "--hours", f"{max(0.3, hours_left):.2f}"])
print(f"\nMAIN exit={code}; FAILED lines: {[l.strip()[:120] for l in failures(OUT) if 'FAILED' in l]}")
if not glob.glob(os.path.join(OUT, "results", "report.md")):
    stream([sys.executable, "-m", "mlfrag.run", "--preset", PRESET, "--out", OUT, "--stages", "analysis"])

# ---------------------------------------------------------------- 6. show + zip
from IPython.display import Image, Markdown, display
rep = os.path.join(OUT, "results", "report.md")
if os.path.exists(rep):
    display(Markdown(open(rep, encoding="utf-8").read().split("## Appendix")[0]))
for png in sorted(glob.glob(os.path.join(OUT, "results", "figs", "*.png"))):
    display(Image(filename=png))
zip_base = "/kaggle/working/mlf_results"
tmp = "/kaggle/working/_mlf_zip"
shutil.rmtree(tmp, ignore_errors=True)
for sub in ("results", "logs", "timing"):
    if os.path.exists(os.path.join(OUT, sub)):
        shutil.copytree(os.path.join(OUT, sub), os.path.join(tmp, sub))
for f in ("config.json", "items.jsonl"):
    if os.path.exists(os.path.join(OUT, f)):
        shutil.copy(os.path.join(OUT, f), tmp)
shutil.make_archive(zip_base, "zip", tmp)
shutil.rmtree(tmp, ignore_errors=True)
print(f"\nDone in {(time.time() - T0) / 3600:.2f} h. Download {zip_base}.zip. Raw arrays stay in {OUT} "
      "(save the notebook version as a dataset to resume or re-analyse).")
