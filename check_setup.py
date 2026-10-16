"""
check_setup.py - run this once after setting things up:   python check_setup.py
Tells you what is in place and what is still missing, before you open the app.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv
    load_dotenv(HERE / ".env")
except ImportError:
    pass

BASE = Path(os.environ.get("CEREBRA_BASE_DIR", HERE / "data"))
CKPT = os.environ.get("CEREBRA_CHECKPOINT", "best_brats_ssa.pt")
problems = []


def line(ok, text, fix=""):
    print(("  [ok]      " if ok else "  [missing] ") + text)
    if not ok:
        problems.append(fix or text)


print(f"\nPython {sys.version.split()[0]} in {sys.prefix}")
line((3, 10) <= sys.version_info[:2] <= (3, 12), "Python 3.10 to 3.12",
     "Use Python 3.10, 3.11 or 3.12 for the virtual environment.")

print("\nPackages")
for mod in ["torch", "monai", "nibabel", "streamlit", "google.genai", "sentence_transformers", "pypdf", "markdown"]:
    try:
        __import__(mod)
        line(True, mod)
    except Exception:
        line(False, mod, f"pip install -r requirements.txt  (and install torch first; '{mod}' did not import)")

print("\nCompute")
try:
    import torch
    if torch.cuda.is_available():
        print(f"  [ok]      GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("  [info]    No CUDA GPU found. The app still works on the CPU, just more slowly.")
except Exception:
    pass

print(f"\nData folder: {BASE}")
line(BASE.is_dir(), "data folder exists", f"Create {BASE} and put the files in it (see README).")
ck = BASE / CKPT
line(ck.is_file(), f"checkpoint {CKPT}", f"Copy the trained checkpoint to {ck} (or change the name in the app's Paths box).")
if ck.is_file():
    try:
        sys.path.insert(0, str(HERE))
        import pipeline
        state = torch.load(str(ck), map_location="cpu", weights_only=False)
        if isinstance(state, dict):
            for k in ("model_state_dict", "state_dict", "model", "net"):
                if isinstance(state.get(k), dict):
                    state = state[k]
                    break
            print("            model config:", pipeline.infer_segresnet_config(state))
    except Exception as e:
        print(f"  [warn]    could not read the checkpoint: {e}")

root = BASE / "BraTS-Africa"
n_seg = len(list(root.rglob("*-seg.nii.gz"))) if root.is_dir() else 0
line(root.is_dir(), "BraTS-Africa folder", f"Copy BraTS-Africa into {BASE}.")
if root.is_dir():
    print(f"            {len(list(root.glob('*/*')))} patient folders, {n_seg} with a ground-truth segmentation")

pdfs = list((BASE / "medical_documents").rglob("*.pdf")) if (BASE / "medical_documents").is_dir() else []
line(bool(pdfs), f"guideline PDFs in medical_documents ({len(pdfs)} found)",
     f"Copy your guideline PDFs into {BASE / 'medical_documents'}.")

print("\nAPI key")
line(bool(os.environ.get("GEMINI_API_KEY")), "GEMINI_API_KEY set",
     "Copy .env.example to .env and paste your key (or type it in the app's sidebar).")

print("\nAll set. Start the app with:  streamlit run app.py\n" if not problems else
      "\nStill to do:\n" + "\n".join(f"  - {p}" for p in problems) + "\n")
