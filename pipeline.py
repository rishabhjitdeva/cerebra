"""
pipeline.py - your Colab pipeline, refactored into an importable module.

Same logic as the notebook cell (inference -> ground-truth validation -> guideline RAG ->
Gemini report -> code verification). What changed:
  * globals became a Config object, so the UI can change settings per run
  * print() became a log callback, so the UI can stream progress
  * no Colab-only calls (drive.mount / userdata): the API key is passed in
  * the GPU is optional (falls back to CPU with a warning instead of raising)
  * models and the retriever are cached in memory between runs
"""
import datetime
import hashlib
import io
import json
import re
import shutil
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from monai.networks.nets import SegResNet
from monai.transforms import (Compose, ConcatItemsd, CropForegroundd, EnsureChannelFirstd, EnsureTyped,
                              LoadImaged, NormalizeIntensityd, ResizeD)
from PIL import Image
from conformance import run_conformance
from pypdf import PdfReader
from scipy.ndimage import binary_erosion, distance_transform_edt, label as cc_label
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PIPELINE_VERSION = "v7-local (guideline conformance check)"

MODALITIES = ["t1n", "t1c", "t2w", "t2f"]
MODALITY_TOKENS = MODALITIES
LABEL_NAMES = {0: "background", 1: "non-enhancing tumor core", 2: "peritumoral edema", 3: "enhancing tumor"}
CLASS_KEYS = {1: "non_enhancing_core", 2: "edema", 3: "enhancing_tumor"}
CMAP = ListedColormap(["none", "red", "green", "yellow"])
VERDICTS = ["SUPPORTED", "PARTIALLY SUPPORTED", "NOT SUPPORTED", "INSUFFICIENT EVIDENCE"]


# =====================================================================
#  CONFIG
# =====================================================================
@dataclass
class Config:
    base_dir: str = str(Path(__file__).resolve().parent / "data")
    patient_id: str = ""
    checkpoint_name: str = "best_brats_ssa.pt"
    patient_root_name: str = "BraTS-Africa"
    patient_dir_override: str = ""
    rerun_inference: bool = False
    size: tuple = (96, 96, 64)
    image_resize_mode: str = "trilinear"
    force_reports: bool = False
    model: str = "gemini-2.5-flash"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    use_embeddings: bool = True
    chunk_words: int = 180
    chunk_overlap: int = 40
    per_topic: int = 2
    dense_min: float = 0.30
    tfidf_min: float = 0.05
    dice_good: float = 0.80
    dice_fair: float = 0.50
    low_prob: float = 0.60
    overlay_modalities: tuple = ("t1c", "t2f")
    force_overlays: bool = False
    self_audit: bool = True
    gemini_api_key: str = ""
    conf_min_diff: float = 0.5                # conformance: min intensity difference, in SD units
    conf_adj_vox: int = 3                     # conformance: "around the tumor" means within this many voxels
    conf_adj_share: float = 0.5               # conformance: share of the core that must be near edema
    llm_queries: bool = False                  # let Gemini write extra search queries from the findings
    use_figures: bool = True                  # multimodal retrieval of figures from the guideline PDFs
    figure_embed_model: str = "clip-ViT-B-32" # text and images share one embedding space
    fig_top: int = 2                          # figures kept per query
    fig_min_text: float = 0.20                # min CLIP similarity, text query -> figure
    fig_min_image: float = 0.50               # min CLIP similarity, overlay image -> figure
    min_fig_side: int = 120                   # ignore tiny icons and logos (pixels)

    @property
    def base(self):
        return Path(self.base_dir)

    @property
    def pdf_dir(self):
        return self.base / "medical_documents"

    @property
    def txt_dir(self):
        return self.base / "extracted_text_pages"

    @property
    def infer_dir(self):
        return self.base / "inference_results"

    @property
    def chunk_file(self):
        return self.base / "chunks_v2.json"

    @property
    def emb_file(self):
        return self.base / "chunk_embeddings_v2.npz"

    @property
    def fig_dir(self):
        return self.base / "extracted_figures"

    @property
    def fig_manifest(self):
        return self.base / "figures_manifest.json"

    @property
    def fig_emb_file(self):
        return self.base / "figure_embeddings.npz"

    @property
    def checkpoint_path(self):
        return self.base / self.checkpoint_name


def _noop(*a, **k):
    pass


# =====================================================================
#  SMALL UTILITIES
# =====================================================================
def jdefault(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def J(obj, indent=2):
    return json.dumps(obj, indent=indent, default=jdefault)


def fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def md_cell(s):
    return str(s).replace("|", "/").replace("\n", " ").strip()


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(md_cell(c) for c in r) + " |")
    return "\n".join(out)


# =====================================================================
#  DISCOVERY HELPERS (used by the UI)
# =====================================================================
def list_patients(cfg):
    """All patient folders under <base>/<patient_root>/<category>/<patient>, with processing status."""
    root = cfg.base / cfg.patient_root_name
    found = {}
    if root.exists():
        for d in root.glob("*/*"):
            if d.is_dir():
                found[d.name] = str(d)
    out = []
    for pid, path in sorted(found.items()):
        d = cfg.infer_dir / pid
        out.append({"patient_id": pid, "path": path,
                    "inferred": (d / "rag_features.json").exists(),
                    "reported": (d / "report_v2" / f"{pid}_report.md").exists()})
    return out


def case_files(cfg, pid):
    d = cfg.infer_dir / pid
    rd = d / "report_v2"
    return {"dir": d, "report_dir": rd, "report": rd / f"{pid}_report.md", "results": rd / f"{pid}_results.json",
            "rag": d / "rag_features.json", "pred": d / "prediction_resized.nii.gz",
            "label": d / "label_resized.nii.gz", "overlays": d / "overlays_v2"}


# =====================================================================
#  STAGE A: INFERENCE
# =====================================================================
def find_patient_dir(cfg, pid, log=_noop):
    if cfg.patient_dir_override:
        d = Path(cfg.patient_dir_override)
        if not d.is_dir():
            raise FileNotFoundError(f"Patient folder override is not a folder: {d}")
        return d
    root = cfg.base / cfg.patient_root_name
    if not root.exists():
        raise FileNotFoundError(f"Patient root folder not found: {root}")
    hits = [d for d in root.glob(f"*/{pid}") if d.is_dir()] or [d for d in root.rglob(pid) if d.is_dir()]
    if not hits:
        raise FileNotFoundError(f"No folder named '{pid}' under {root}. Check the patient ID spelling.")
    if len(hits) > 1:
        log("warning: several folders match, using the first: " + str([str(h) for h in hits]))
    return hits[0]


def get_patient_files(patient_dir, with_label=True):
    files = sorted(f for f in Path(patient_dir).iterdir() if f.name.lower().endswith((".nii", ".nii.gz")))
    case = {}
    for m in MODALITIES:
        hit = next((f for f in files if f"-{m}." in f.name.lower() or f"_{m}." in f.name.lower()), None)
        if hit is None:
            raise FileNotFoundError(f"Modality '{m}' not found in {patient_dir}. Files: {[f.name for f in files]}")
        case[m] = str(hit)
    seg = next((f for f in files if re.search(r"[-_]seg\.nii", f.name.lower())), None)
    if with_label and seg is not None:
        case["label"] = str(seg)
    return case, seg


def build_transforms(cfg, with_label):
    img_keys = MODALITIES + (["label"] if with_label else [])
    crop_keys = ["image"] + (["label"] if with_label else [])
    # Same order as train_brats_ssa.py: crop on the raw image, THEN normalise, then resize.
    # (Normalising first would turn background-adjacent brain voxels negative and the default
    # crop rule "value > 0" would then cut the brain down to its brightest half.)
    pre = Compose([
        LoadImaged(keys=img_keys),
        EnsureChannelFirstd(keys=img_keys, channel_dim="no_channel"),
        ConcatItemsd(keys=MODALITIES, name="image", dim=0),
        CropForegroundd(keys=crop_keys, source_key="image", allow_smaller=True),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])
    if with_label:
        post = Compose([ResizeD(keys=crop_keys, spatial_size=cfg.size, mode=(cfg.image_resize_mode, "nearest")),
                        EnsureTyped(keys=crop_keys)])
    else:
        post = Compose([ResizeD(keys="image", spatial_size=cfg.size, mode=cfg.image_resize_mode),
                        EnsureTyped(keys="image")])
    return pre, post


def infer_segresnet_config(state):
    first = next((k for k in ("convInit.conv.weight", "conv_initial.conv.weight") if k in state), None)
    if first is None:
        raise KeyError("first-conv weight not found; checkpoint keys start with: " + ", ".join(list(state)[:5]))
    final = next((k for k in ("conv_final.2.conv.weight",) if k in state), None)
    if final is None:
        raise KeyError("final-conv weight 'conv_final.2.conv.weight' not found")
    cfg = {"init_filters": int(state[first].shape[0]),
           "in_channels": int(state[first].shape[1]),
           "out_channels": int(state[final].shape[0])}
    down, up = {}, {}
    for k in state:
        m = re.match(r"down_layers\.(\d+)\.(\d+)\.conv1\.conv\.weight$", k)
        if m:
            down.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
        m = re.match(r"up_layers\.(\d+)\.(\d+)\.conv1\.conv\.weight$", k)
        if m:
            up.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
    cfg["blocks_down"] = [len(down[i]) for i in sorted(down)]
    cfg["blocks_up"] = [len(up[i]) for i in sorted(up)]
    if not cfg["blocks_down"] or not cfg["blocks_up"]:
        raise KeyError("could not read block counts")
    return cfg


_MODEL_CACHE = {}


def load_model(checkpoint_path, device, log=_noop):
    key = (str(checkpoint_path), Path(checkpoint_path).stat().st_mtime, str(device))
    if key in _MODEL_CACHE:
        log("model loaded from memory cache")
        return _MODEL_CACHE[key]
    try:
        ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(str(checkpoint_path), map_location=device)
    if isinstance(ckpt, torch.nn.Module):
        model = ckpt.to(device).eval()
        _MODEL_CACHE[key] = model
        return model
    state = ckpt
    if isinstance(ckpt, dict):
        for k in ("model_state_dict", "state_dict", "model", "net"):
            if isinstance(ckpt.get(k), dict):
                state = ckpt[k]
                break
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    try:
        mcfg = infer_segresnet_config(state)
        log("SegResNet config read from checkpoint: " + str(mcfg))
    except Exception as e:
        mcfg = {"init_filters": 8, "in_channels": 4, "out_channels": 4,
                "blocks_down": [1, 2, 2, 4], "blocks_up": [1, 1, 1]}
        log(f"could not read config from checkpoint ({e}); trying defaults: {mcfg}")
    if mcfg["out_channels"] != 4 or mcfg["in_channels"] != 4:
        raise ValueError(f"Checkpoint has {mcfg['in_channels']} input / {mcfg['out_channels']} output channels; "
                         "this pipeline expects 4 modalities and 4 classes (labels 0-3).")
    model = SegResNet(spatial_dims=3, dropout_prob=0.0, **mcfg).to(device)
    try:
        model.load_state_dict(state, strict=True)
    except Exception as e:
        raise RuntimeError("Checkpoint does not match the SegResNet built here. Details: " + str(e)[:600])
    model.eval()
    _MODEL_CACHE[key] = model
    return model


def write_latest_pointer(cfg, pid):
    cfg.infer_dir.mkdir(parents=True, exist_ok=True)
    (cfg.infer_dir / "latest_run.json").write_text(json.dumps(
        {"patient": pid, "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}, indent=2),
        encoding="utf-8")


def run_inference(cfg, patient_dir, output_dir, log=_noop):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        log("warning: no GPU found, running on CPU (slower but works at this input size)")
    log(f"device: {device} | checkpoint: {cfg.checkpoint_path.name}")
    model = load_model(cfg.checkpoint_path, device, log)

    _, seg_file = get_patient_files(patient_dir, with_label=False)
    with_label = seg_file is not None
    case, _ = get_patient_files(patient_dir, with_label=with_label)
    pre, post = build_transforms(cfg, with_label)
    data = pre(case)
    cropped_shape = tuple(int(x) for x in data["image"].shape[1:])
    data = post(data)

    image_np = np.asarray(data["image"]).astype(np.float32)
    image = torch.as_tensor(image_np).unsqueeze(0).to(device)
    log(f"input tensor shape: {tuple(image.shape)} | cropped shape before resize: {cropped_shape}")

    with torch.inference_mode():
        probabilities = torch.softmax(model(image), dim=1)
        prediction = torch.argmax(probabilities, dim=1)
    prediction = prediction[0].cpu().numpy().astype(np.uint8)
    probabilities = probabilities[0].cpu().numpy().astype(np.float32)
    log("predicted labels: " + str(np.unique(prediction).tolist()))

    SIZE = cfg.size
    ref = nib.load(case[MODALITIES[0]])
    orig_shape = tuple(int(x) for x in ref.shape[:3])
    orig_spacing = tuple(float(z) for z in ref.header.get_zooms()[:3])
    eff_spacing = tuple(orig_spacing[i] * cropped_shape[i] / SIZE[i] for i in range(3))
    affine = np.diag(list(eff_spacing) + [1.0])
    geometry = {"original_shape": list(orig_shape), "original_voxel_spacing_mm": list(orig_spacing),
                "cropped_shape_before_resize": list(cropped_shape), "model_input_size": list(SIZE),
                "effective_voxel_spacing_mm": [round(x, 4) for x in eff_spacing],
                "orientation_codes": list(nib.aff2axcodes(ref.affine)),
                "note": "Prediction, resized MRI and resized ground truth share the model grid "
                        "(brain crop resized to model_input_size). Spacing there is approximate."}

    nib.save(nib.Nifti1Image(prediction, affine), output_dir / "prediction_resized.nii.gz")
    for c in range(probabilities.shape[0]):
        nib.save(nib.Nifti1Image(probabilities[c], affine), output_dir / f"probability_class_{c}.nii.gz")
    for i, m in enumerate(MODALITIES):
        nib.save(nib.Nifti1Image(image_np[i], affine), output_dir / f"input_{m}_resized.nii.gz")

    label_file = output_dir / "label_resized.nii.gz"
    if with_label:
        lab = np.rint(np.asarray(data["label"])[0]).astype(np.int16)
        if (lab == 4).any():
            lab[lab == 4] = 3
            geometry["label_note"] = "ground-truth label 4 (enhancing) remapped to 3"
        log("ground-truth labels in model space: " + str({int(k): int((lab == k).sum()) for k in np.unique(lab)}))
        nib.save(nib.Nifti1Image(lab, affine), label_file)
        d = 2 * ((prediction > 0) & (lab > 0)).sum() / max(int((prediction > 0).sum() + (lab > 0).sum()), 1)
        log(f"quick check: whole-tumor Dice vs ground truth (model space) = {d:.3f}")
    else:
        if label_file.exists():
            label_file.unlink()
        log("no ground-truth (-seg) file for this patient; Dice will not be computed")

    tumor = prediction > 0
    max_prob = np.max(probabilities, axis=0)
    rag_features = {
        "patient": Path(patient_dir).name,
        "checkpoint": str(cfg.checkpoint_path),
        "input_modalities": MODALITIES,
        "input_tensor_shape": list(image.shape),
        "prediction_shape": list(prediction.shape),
        "label_mapping": {"0": "background", "1": "necrotic_non_enhancing_tumor", "2": "edema",
                          "3": "enhancing_tumor",
                          "status": "BraTS 2023 mapping; matches the training script, which reports Dice for labels 1, 2, 3 as core, edema, enhancing"},
        "predicted_labels": [int(x) for x in np.unique(prediction)],
        "class_voxel_counts": {str(k): int((prediction == k).sum()) for k in range(4)},
        "total_voxels": int(prediction.size),
        "predicted_tumor_voxels": int(tumor.sum()),
        "predicted_tumor_fraction": float(tumor.sum() / prediction.size),
        "mean_tumor_confidence": float(max_prob[tumor].mean()) if tumor.any() else None,
        "ground_truth_available": bool(with_label),
        "geometry": geometry,
        "output_files": {"prediction": str(output_dir / "prediction_resized.nii.gz")},
        "limitations": ["Mean confidence does not establish segmentation accuracy.",
                        "The class mapping must be confirmed from the training code.",
                        "This output is not a clinical diagnosis."],
    }
    (output_dir / "rag_features.json").write_text(json.dumps(rag_features, indent=2), encoding="utf-8")
    write_latest_pointer(cfg, Path(patient_dir).name)
    return rag_features


def inference_up_to_date(cfg, out_dir, patient_dir):
    rf = out_dir / "rag_features.json"
    needed = [rf, out_dir / "prediction_resized.nii.gz", out_dir / f"input_{MODALITIES[0]}_resized.nii.gz"]
    if not all(f.exists() for f in needed):
        return False
    try:
        j = json.loads(rf.read_text(encoding="utf-8"))
    except Exception:
        return False
    _, seg_file = get_patient_files(patient_dir, with_label=False)
    if seg_file is not None and not (out_dir / "label_resized.nii.gz").exists():
        return False
    return (j.get("patient") == cfg.patient_id and "geometry" in j
            and rf.stat().st_mtime >= cfg.checkpoint_path.stat().st_mtime)


def stage_inference(cfg, log=_noop):
    pid = cfg.patient_id.strip()
    if not pid:
        raise ValueError("Choose a patient first.")
    if not cfg.checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint_path}")
    patient_dir = find_patient_dir(cfg, pid, log)
    if patient_dir.name != pid:
        raise ValueError(f"Patient folder '{patient_dir.name}' does not match patient ID '{pid}'.")
    log("patient folder: " + str(patient_dir))
    out_dir = cfg.infer_dir / pid
    if inference_up_to_date(cfg, out_dir, patient_dir) and not cfg.rerun_inference:
        log("up-to-date inference outputs found; skipping the model")
        write_latest_pointer(cfg, pid)
        return "skipped"
    run_inference(cfg, patient_dir, out_dir, log)
    log("inference complete: " + str(out_dir))
    return "ran"


# =====================================================================
#  STEP 1: PDF -> TEXT
# =====================================================================
_ocr_ready = None


def ensure_ocr(log=_noop):
    """OCR is optional and only used for scanned PDF pages. Needs: pip install pytesseract pdf2image,
    plus the Tesseract and Poppler programs on the machine."""
    global _ocr_ready
    if _ocr_ready is not None:
        return _ocr_ready
    try:
        import pdf2image  # noqa: F401
        import pytesseract  # noqa: F401
        _ocr_ready = shutil.which("tesseract") is not None
        if not _ocr_ready:
            log("OCR packages found but the Tesseract program is not installed; scanned pages will be skipped")
    except ImportError:
        log("a scanned page needs OCR, which is not set up (optional); skipping. "
            "See the README, 'Optional: scanned PDFs'.")
        _ocr_ready = False
    return _ocr_ready


def ocr_page(pdf_path, page_no):
    from pdf2image import convert_from_path
    import pytesseract
    imgs = convert_from_path(str(pdf_path), dpi=200, first_page=page_no, last_page=page_no)
    return pytesseract.image_to_string(imgs[0]) if imgs else ""


def stage_extract_pdfs(cfg, log=_noop):
    cfg.txt_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.pdf_dir.exists():
        raise FileNotFoundError(f"PDF folder not found: {cfg.pdf_dir}")
    pdfs = sorted(p for p in cfg.pdf_dir.rglob("*") if p.suffix.lower() == ".pdf")
    log(f"PDFs found: {len(pdfs)}")
    for pdf in pdfs:
        rel = pdf.relative_to(cfg.pdf_dir).with_suffix(".txt")
        out = cfg.txt_dir / rel
        if out.exists() and out.stat().st_mtime >= pdf.stat().st_mtime:
            log(f"skip (already done): {rel}")
            continue
        try:
            reader = PdfReader(str(pdf))
            pages_out, n_ocr = [], 0
            for i, pg in enumerate(reader.pages, 1):
                txt = (pg.extract_text() or "").strip()
                if len(txt) < 30 and ensure_ocr(log):
                    try:
                        txt = ocr_page(pdf, i).strip()
                        n_ocr += 1
                    except Exception as e:
                        log(f"OCR failed on page {i}: {e}")
                pages_out.append(f"<<<PAGE {i}>>>\n{txt}")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("\n".join(pages_out), encoding="utf-8")
            log(f"saved: {rel} ({len(reader.pages)} pages, {n_ocr} via OCR)")
        except Exception as e:
            log(f"FAILED: {pdf.name} -> {e}")


# =====================================================================
#  STEP 2: CHUNKING + HYBRID RETRIEVER
# =====================================================================
def chunk_words(text, size, overlap):
    words, chunks, start = text.split(), [], 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap
    return chunks


def build_chunks(cfg, log=_noop):
    if cfg.chunk_overlap >= cfg.chunk_words:
        raise ValueError("Chunk overlap must be smaller than chunk size.")
    doc_chunks = []
    for f in sorted(cfg.txt_dir.rglob("*.txt")):
        raw = f.read_text(encoding="utf-8", errors="ignore")
        parts_ = re.split(r"<<<PAGE (\d+)>>>", raw)
        pages = [(int(parts_[i]), parts_[i + 1]) for i in range(1, len(parts_) - 1, 2)]
        cid = 0
        for page_no, page_text in pages:
            if len(page_text.split()) < 25:
                continue
            for c in chunk_words(page_text, cfg.chunk_words, cfg.chunk_overlap):
                doc_chunks.append({"chunk_id": cid, "source": str(f.relative_to(cfg.txt_dir)), "page": page_no,
                                   "text": c})
                cid += 1
    if not doc_chunks:
        raise ValueError("No text chunks. Check the PDFs (scanned files need OCR to have worked).")
    cfg.chunk_file.write_text(J(doc_chunks), encoding="utf-8")
    log(f"chunks: {len(doc_chunks)}")
    return doc_chunks


class HybridRetriever:
    def __init__(self, cfg, chunks, log=_noop):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.tfidf = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.tmat = self.tfidf.fit_transform(texts)
        self.emb, self.enc = None, None
        self.topic_cache = {}
        if cfg.use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self.enc = SentenceTransformer(cfg.embed_model)
                self.enc.max_seq_length = 256
                key = hashlib.md5((cfg.embed_model + "||".join(texts)).encode("utf-8")).hexdigest()
                if cfg.emb_file.exists() and str(np.load(cfg.emb_file, allow_pickle=True)["key"]) == key:
                    self.emb = np.load(cfg.emb_file, allow_pickle=True)["emb"]
                    log("embeddings loaded from cache")
                else:
                    self.emb = self.enc.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                                               batch_size=32)
                    np.savez(cfg.emb_file, emb=self.emb, key=key)
                    log("embeddings computed and cached")
            except Exception as e:
                log(f"embeddings unavailable, using TF-IDF only: {e}")
                self.emb, self.enc = None, None

    @property
    def dense_available(self):
        return self.emb is not None

    def search(self, query, top_n=15):
        t = cosine_similarity(self.tfidf.transform([query]), self.tmat).ravel()
        n = len(t)
        rank_t = np.empty(n)
        rank_t[np.argsort(-t)] = np.arange(n)
        fused = 1.0 / (60 + rank_t)
        d = np.zeros(n)
        if self.dense_available:
            q = self.enc.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            d = self.emb @ q
            rank_d = np.empty(n)
            rank_d[np.argsort(-d)] = np.arange(n)
            fused = fused + 1.0 / (60 + rank_d)
        idx = np.argsort(-fused)[:top_n]
        return [{"idx": int(i), "fused": float(fused[i]), "tfidf": float(t[i]), "dense": float(d[i])} for i in idx]


_RETRIEVER_CACHE = {}


def get_retriever(cfg, log=_noop):
    """Chunks + retriever, rebuilt only when the extracted text or retrieval settings change."""
    doc_chunks = build_chunks(cfg, log)
    sig = hashlib.md5(("||".join(c["text"] for c in doc_chunks) + cfg.embed_model + str(cfg.use_embeddings))
                      .encode("utf-8")).hexdigest()
    if sig in _RETRIEVER_CACHE:
        log("retriever reused from memory")
        return doc_chunks, _RETRIEVER_CACHE[sig]
    r = HybridRetriever(cfg, doc_chunks, log)
    _RETRIEVER_CACHE.clear()
    _RETRIEVER_CACHE[sig] = r
    log("dense retrieval: " + str(r.dense_available))
    return doc_chunks, r


TOPICS = {
    "region_edema": {"label": 2, "keywords": ["edema", "oedema", "flair", "peritumoral", "t2"],
                     "queries": ["peritumoral edema appearance on T2 FLAIR MRI in brain tumors",
                                 "FLAIR hyperintensity surrounding a brain tumor includes edema and infiltrating tumor"]},
    "region_non_enhancing_core": {"label": 1, "keywords": ["necro", "non-enhancing", "nonenhancing", "cyst", "core"],
                                  "queries": ["non-enhancing tumor core and necrosis on MRI",
                                              "necrotic tumor core in brain tumor imaging"]},
    "region_enhancing_tumor": {"label": 3, "keywords": ["enhanc", "contrast", "t1ce", "gadolinium", "t1c"],
                               "queries": ["enhancing tumor on contrast-enhanced T1-weighted MRI",
                                           "contrast enhancement and blood-brain barrier disruption in brain tumors"]},
    "segmentation_limitations": {"label": None, "keywords": ["segmentation", "automated", "algorithm", "dice", "variab"],
                                 "queries": ["limitations of automated brain tumor segmentation",
                                             "inter-rater variability and accuracy of tumor segmentation Dice score"]},
    "clinical_correlation": {"label": None, "keywords": ["clinical", "radiolog", "histolog", "biopsy", "correlat"],
                             "queries": ["MRI findings require clinical correlation and radiologist interpretation",
                                         "imaging alone is not sufficient for diagnosis of brain tumor"]},
}
GENERIC_KEYWORDS = ["tumor", "tumour", "glioma", "enhanc", "edema", "oedema", "necro", "lesion"]


def retrieve_topic(cfg, retriever, doc_chunks, name, queries, keywords):
    key = (name, tuple(queries), cfg.per_topic, cfg.dense_min, cfg.tfidf_min)
    if key in retriever.topic_cache:
        return retriever.topic_cache[key]

    def relevant(r):
        txt = doc_chunks[r["idx"]]["text"].lower()
        kw_ok = any(k in txt for k in keywords)
        sc_ok = r["dense"] >= cfg.dense_min if retriever.dense_available else r["tfidf"] >= cfg.tfidf_min
        return kw_ok and sc_ok

    cand = {}
    for q in queries:
        for r in retriever.search(q):
            if r["idx"] not in cand or r["fused"] > cand[r["idx"]]["fused"]:
                cand[r["idx"]] = r
    rel = sorted((r for r in cand.values() if relevant(r)), key=lambda r: -r["fused"])[:cfg.per_topic]
    retriever.topic_cache[key] = rel
    return rel


# =====================================================================
#  QUERY CONSTRUCTION: search queries are built from THIS case's findings
#  1) a small fixed base per topic (so every region is always covered)
#  2) queries added by rules when the findings show something specific
#     (a missed region, over/under-estimation, low confidence, fragmented lesion)
#  3) queries written by Gemini from the structured findings (optional)
# =====================================================================
REGION_KEYS = {1: ("region_non_enhancing_core", "non_enhancing_core", "non-enhancing tumor core"),
               2: ("region_edema", "edema", "peritumoral edema"),
               3: ("region_enhancing_tumor", "enhancing_tumor", "enhancing tumor")}


def build_topics(cfg, predicted, metrics, lesion, confidence, region_names):
    topics = {k: {"label": v["label"], "keywords": list(v["keywords"]), "queries": list(v["queries"])}
              for k, v in TOPICS.items()}
    topics["case_pattern"] = {"label": None, "keywords": list(GENERIC_KEYWORDS),
                              "queries": ["MRI appearance of brain tumor with "
                                          + (", ".join(region_names) or "no segmented regions")]}
    qlog = [{"topic": k, "query": q,
             "source": "built from the regions the model predicted" if k == "case_pattern" else "fixed base query"}
            for k, v in topics.items() for q in v["queries"]]

    def add(topic, query):
        if query not in topics[topic]["queries"]:
            topics[topic]["queries"].append(query)
            qlog.append({"topic": topic, "query": query, "source": "added by a rule from this case's findings"})

    low_key = f"fraction_below_{cfg.low_prob}"
    for lab, (tname, ckey, phrase) in REGION_KEYS.items():
        m = (metrics.get("per_class") or {}).get(ckey)
        if m:
            vd = m.get("volume_diff_pct")
            if m["gt_ml"] > 0 and m["pred_ml"] == 0:
                add(tname, f"{phrase} small or subtle on MRI and often missed by automated segmentation")
            elif m["pred_ml"] > 0 and m["gt_ml"] == 0:
                add(tname, f"false positive {phrase} segmentation, causes and mimics on MRI")
            elif vd is not None and vd > 25:
                add(tname, f"overestimation of {phrase} volume by automated segmentation")
            elif vd is not None and vd < -25:
                add(tname, f"underestimation of {phrase} volume by automated segmentation")
        c = confidence.get(ckey) if confidence.get("available") else None
        if c and c.get(low_key, 0) > 0.3:
            add(tname, f"uncertain boundaries and low contrast of {phrase} on MRI")
    if 3 in predicted and 1 not in predicted:
        add("case_pattern", "enhancing tumor without a necrotic core imaging features")
    if lesion.get("n_connected_components", 0) > 1:
        add("case_pattern", "multifocal or multicomponent brain tumor on MRI")
    if any((m or {}).get("dice") is not None and m["dice"] < cfg.dice_fair
           for m in (metrics.get("per_class") or {}).values()):
        add("segmentation_limitations", "why small tumor subregions get low Dice in automated segmentation")
    return topics, qlog


def llm_queries(cfg, client, findings_json, log=_noop):
    """Gemini writes a few extra retrieval queries from the structured findings (no patient identifiers)."""
    from google.genai import types
    prompt = ("You write search queries for a library of radiology guideline PDFs. Below are the structured findings "
              "of an automated brain tumor segmentation. Write 4 to 6 short queries (6 to 16 words each) that would "
              "retrieve guideline text useful for explaining THIS case: the regions found, discrepancies, uncertainty "
              "and limitations. Return JSON only: "
              '{"queries":[{"query":"...","keywords":["3 to 6 lowercase words a relevant passage should contain"]}]}'
              "\n\n" + findings_json)
    raw, _ = call_gemini(client, cfg.model, [types.Part.from_text(text=prompt)], "You output valid JSON only.",
                         json_mode=True, temperature=0.2, log=log)
    data = parse_json(raw) or {}
    out = []
    for q in data.get("queries", [])[:6]:
        if isinstance(q, dict) and isinstance(q.get("query"), str) and 15 <= len(q["query"]) <= 220:
            kws = [str(k).lower() for k in q.get("keywords", []) if isinstance(k, str)][:6]
            out.append({"query": q["query"].strip(), "keywords": kws or list(GENERIC_KEYWORDS)})
    return out


# =====================================================================
#  STEP 2b: FIGURES FROM THE GUIDELINE PDFs + CROSS-MODAL (CLIP) RETRIEVAL
#  Text queries and the MRI overlay image are both matched against guideline figures.
# =====================================================================
MAX_FIGURES = 400


def _page_caption(page_text, limit=240):
    for ln in page_text.splitlines():
        s = ln.strip()
        if re.match(r"^fig(ure)?\.?\s*\d+", s, re.I):
            return s[:limit]
    return ""


def stage_extract_figures(cfg, log=_noop):
    """Pull embedded images out of the guideline PDFs (skips tiny images and duplicates)."""
    if not cfg.pdf_dir.exists():
        return []
    pdfs = sorted(p for p in cfg.pdf_dir.rglob("*") if p.suffix.lower() == ".pdf")
    newest_pdf = max((p.stat().st_mtime for p in pdfs), default=0.0)
    if cfg.fig_manifest.exists() and cfg.fig_manifest.stat().st_mtime >= newest_pdf:
        figs = [f for f in json.loads(cfg.fig_manifest.read_text(encoding="utf-8")) if Path(f["path"]).exists()]
        if figs:
            log(f"figures: {len(figs)} (cached)")
            return figs
    cfg.fig_dir.mkdir(parents=True, exist_ok=True)
    figs, seen = [], set()
    for pdf in pdfs:
        try:
            reader = PdfReader(str(pdf))
        except Exception as e:
            log(f"figures: could not open {pdf.name}: {e}")
            continue
        for pno, page in enumerate(reader.pages, 1):
            if len(figs) >= MAX_FIGURES:
                break
            try:
                imgs = list(page.images)
            except Exception:
                continue
            if not imgs:
                continue
            try:
                ptxt = page.extract_text() or ""
            except Exception:
                ptxt = ""
            cap = _page_caption(ptxt)
            for k, im in enumerate(imgs):
                try:
                    pil = im.image.convert("RGB")
                except Exception:
                    continue
                if min(pil.size) < cfg.min_fig_side:
                    continue
                h = hashlib.md5(pil.resize((16, 16)).tobytes()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                out = cfg.fig_dir / f"{pdf.stem}_p{pno}_{k}.png"
                pil.save(out)
                figs.append({"source": str(pdf.relative_to(cfg.pdf_dir)), "page": pno, "path": str(out),
                             "caption": cap or " ".join(ptxt.split())[:200], "size": list(pil.size)})
    cfg.fig_manifest.write_text(J(figs), encoding="utf-8")
    log(f"figures extracted from the PDFs: {len(figs)}")
    return figs


class FigureRetriever:
    """CLIP embeds figures (images) and queries (text OR image) into the same space."""

    def __init__(self, cfg, figs, log=_noop):
        from sentence_transformers import SentenceTransformer
        self.figs = figs
        self.enc = SentenceTransformer(cfg.figure_embed_model)
        key = hashlib.md5((cfg.figure_embed_model + "||".join(f["path"] for f in figs)).encode("utf-8")).hexdigest()
        if cfg.fig_emb_file.exists() and str(np.load(cfg.fig_emb_file, allow_pickle=True)["key"]) == key:
            self.emb = np.load(cfg.fig_emb_file, allow_pickle=True)["emb"]
            log("figure embeddings loaded from cache")
        else:
            imgs = [Image.open(f["path"]).convert("RGB") for f in figs]
            self.emb = self.enc.encode(imgs, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
            np.savez(cfg.fig_emb_file, emb=self.emb, key=key)
            log("figure embeddings computed and cached")

    def _top(self, q, top_n):
        s = self.emb @ q
        return [{"idx": int(i), "score": float(s[i])} for i in np.argsort(-s)[:top_n]]

    def search_text(self, query, top_n=3):
        return self._top(self.enc.encode([query], normalize_embeddings=True, show_progress_bar=False)[0], top_n)

    def search_image(self, pil_image, top_n=3):
        return self._top(self.enc.encode([pil_image], normalize_embeddings=True, show_progress_bar=False)[0], top_n)


_FIG_CACHE = {}


def get_figure_retriever(cfg, log=_noop):
    """Returns a FigureRetriever, or None if disabled or the PDFs have no usable figures."""
    if not cfg.use_figures:
        log("figure retrieval is switched off")
        return None
    try:
        figs = stage_extract_figures(cfg, log)
        if not figs:
            log("no usable figures in the guideline PDFs; retrieval will be text-only")
            return None
        sig = hashlib.md5((cfg.figure_embed_model + "||".join(f["path"] for f in figs)).encode("utf-8")).hexdigest()
        if sig in _FIG_CACHE:
            return _FIG_CACHE[sig]
        r = FigureRetriever(cfg, figs, log)
        _FIG_CACHE.clear()
        _FIG_CACHE[sig] = r
        return r
    except Exception as e:
        log(f"figure retrieval unavailable, continuing with text-only retrieval: {e}")
        return None


# =====================================================================
#  STEP 3: IMAGE / METRIC HELPERS + GEMINI
# =====================================================================
def load_int(path):
    return np.rint(np.asanyarray(nib.load(str(path)).dataobj)).astype(np.int16)


def surface(m):
    return m & ~binary_erosion(m)


def hd95(p, g, spacing):
    if not p.any() or not g.any():
        return None
    ps, gs = surface(p), surface(g)
    d1 = distance_transform_edt(~gs, sampling=spacing)[ps]
    d2 = distance_transform_edt(~ps, sampling=spacing)[gs]
    return round(float(np.percentile(np.concatenate([d1, d2]), 95)), 2)


def seg_metrics(p, g, spacing, vox_ml):
    p, g = p.astype(bool), g.astype(bool)
    ps, gs = int(p.sum()), int(g.sum())
    if ps + gs == 0:
        return {"dice": None, "iou": None, "sensitivity": None, "precision": None, "hd95_mm": None,
                "pred_ml": 0.0, "gt_ml": 0.0, "volume_diff_pct": None, "note": "absent in both"}
    inter = int((p & g).sum())
    return {"dice": round(2 * inter / (ps + gs), 4), "iou": round(inter / int((p | g).sum()), 4),
            "sensitivity": round(inter / gs, 4) if gs else None,
            "precision": round(inter / ps, 4) if ps else None,
            "hd95_mm": hd95(p, g, spacing),
            "pred_ml": round(ps * vox_ml, 3), "gt_ml": round(gs * vox_ml, 3),
            "volume_diff_pct": round((ps - gs) / gs * 100, 1) if gs else None, "note": ""}


def dice_verdict(cfg, m):
    if m["dice"] is None and m["pred_ml"] == 0 and m["gt_ml"] == 0:
        return "SUPPORTED", "absent in both prediction and ground truth"
    if m["gt_ml"] == 0 and m["pred_ml"] > 0:
        return "NOT SUPPORTED", "predicted but absent in ground truth (false positive)"
    if m["pred_ml"] == 0 and m["gt_ml"] > 0:
        return "NOT SUPPORTED", "present in ground truth but not predicted (missed)"
    d = m["dice"]
    if d >= cfg.dice_good:
        return "SUPPORTED", f"Dice {d} >= {cfg.dice_good}"
    if d >= cfg.dice_fair:
        return "PARTIALLY SUPPORTED", f"Dice {d} between {cfg.dice_fair} and {cfg.dice_good}"
    return "NOT SUPPORTED", f"Dice {d} < {cfg.dice_fair}"


def prob_confidence(cfg, case_dir, pred):
    files = [case_dir / f"probability_class_{k}.nii.gz" for k in range(4)]
    if not all(f.exists() for f in files):
        return {"available": False, "note": "probability maps not found"}
    probs = [np.asanyarray(nib.load(str(f)).dataobj).astype(np.float32) for f in files]
    if probs[0].shape != pred.shape:
        return {"available": False, "note": "probability map shape differs from prediction"}
    stack = np.stack(probs)
    if abs(float(stack.sum(0).mean()) - 1.0) > 0.05:
        return {"available": False, "note": "probability maps do not sum to 1 (may be logits)"}
    out = {"available": True}
    for k, n in CLASS_KEYS.items():
        m = pred == k
        out[n] = ({"mean_probability": round(float(probs[k][m].mean()), 4),
                   f"fraction_below_{cfg.low_prob}": round(float((probs[k][m] < cfg.low_prob).mean()), 4)}
                  if m.any() else None)
    return out


def slice_of(vol, plane, i):
    return vol[:, :, i] if plane == "axial" else vol[:, i, :] if plane == "coronal" else vol[i, :, :]


def choose_panels(mask):
    if not mask.any():
        return []
    panels = [("axial", int(mask.sum(axis=(0, 1)).argmax()), "axial (max tumor)"),
              ("coronal", int(mask.sum(axis=(0, 2)).argmax()), "coronal (max tumor)"),
              ("sagittal", int(mask.sum(axis=(1, 2)).argmax()), "sagittal (max tumor)")]
    zs = np.where(mask.any(axis=(0, 1)))[0]
    if zs[-1] > zs[0]:
        for frac, nm in ((0.25, "axial 25% of extent"), (0.75, "axial 75% of extent")):
            z = int(round(zs[0] + frac * (zs[-1] - zs[0])))
            panels.append(("axial", z, nm))
    return panels


def draw_montage(name, img, seg_pred, seg_gt, panels, spacing, out_path):
    asp = {"axial": spacing[1] / spacing[0], "coronal": spacing[2] / spacing[0], "sagittal": spacing[2] / spacing[1]}
    rows_def = [(seg_pred, "prediction")] + ([(seg_gt, "ground truth")] if seg_gt is not None else [])
    fig, axes = plt.subplots(len(rows_def), len(panels), figsize=(2.9 * len(panels), 3.0 * len(rows_def) + 0.5),
                             squeeze=False)
    vals = img[img != 0]
    lo, hi = (np.percentile(vals, 1), np.percentile(vals, 99)) if vals.size else (0, 1)
    for c, (plane, i, title) in enumerate(panels):
        base = np.rot90(slice_of(img, plane, i))
        for r, (seg, lab) in enumerate(rows_def):
            ax = axes[r][c]
            ax.imshow(base, cmap="gray", vmin=lo, vmax=hi, aspect=asp[plane])
            s = np.rot90(slice_of(seg, plane, i))
            ax.imshow(np.ma.masked_where(s == 0, s), cmap=CMAP, vmin=0, vmax=3, alpha=0.5,
                      aspect=asp[plane], interpolation="nearest")
            ax.set_title(f"{lab}\n{title} #{i}", fontsize=8)
            ax.axis("off")
    fig.suptitle(f"{name.upper()}", fontsize=10)
    fig.legend(handles=[Patch(color="red", label="1 non-enhancing core"), Patch(color="green", label="2 edema"),
                        Patch(color="yellow", label="3 enhancing tumor")], loc="lower center", ncol=3, frameon=False)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def to_png_bytes(path, max_side=1600):
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_client(api_key):
    from google import genai
    if not api_key:
        raise RuntimeError("No Gemini API key. Add it in the sidebar, the GEMINI_API_KEY environment variable, "
                           "or Streamlit secrets.")
    return genai.Client(api_key=api_key)


def call_gemini(client, model, parts, system, json_mode=False, max_tokens=8192, temperature=0.2, log=_noop):
    from google.genai import types
    cfg = dict(system_instruction=system, max_output_tokens=max_tokens, temperature=temperature)
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    last = None
    for attempt in range(4):
        try:
            resp = client.models.generate_content(model=model, contents=parts,
                                                  config=types.GenerateContentConfig(**cfg))
            text = (resp.text or "").strip()
            if not text:
                cand = resp.candidates[0] if resp.candidates else None
                raise RuntimeError(f"empty response (finish={getattr(cand, 'finish_reason', None)}; "
                                   f"feedback={resp.prompt_feedback})")
            return text, resp
        except Exception as e:
            last = e
            if any(s in str(e) for s in ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")) and attempt < 3:
                wait = 20 * (attempt + 1)
                log(f"temporary API error, retrying in {wait}s ...")
                time.sleep(wait)
            else:
                break
    raise RuntimeError(f"Gemini call failed: {last}")


def parse_json(text):
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.%-]", " ", s.lower())).strip()


def quote_in_text(quote, text, min_ratio=0.85):
    q, t = norm(quote), norm(text)
    if len(q) < 15:
        return False
    if q in t:
        return True
    m = SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t))
    return m.size >= min_ratio * len(q)


NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
DX_RE = re.compile(r"\b(glioblastoma|astrocytoma|oligodendroglioma|metasta\w+|meningioma|who grade|"
                   r"grade\s*(?:[1-4]|I{1,3}|IV)\b|prognosis|survival|recommend\w*\s+(?:treatment|surgery|chemo\w*|radi\w+)|"
                   r"diagnos\w+\s+(?:of|as|is))", re.I)

SYSTEM_PROMPT = """You are assisting with a research report that validates the output of an automated MRI brain tumor segmentation model against reference guideline excerpts.

Rules:
- Use only the evidence provided. Do not invent findings, numbers, or citations.
- Describe the result as a "model-derived finding" (which regions were segmented). Do NOT give a diagnosis, tumor type, grade, prognosis, or treatment advice.
- Quantitative agreement with ground truth is judged by code. Do not recompute or restate metrics; refer to them qualitatively or copy numbers exactly.
- Every guideline-based claim must cite [DOC n] ids from the excerpts AND include a short verbatim quote (under 25 words) copied exactly from the cited excerpt. If no excerpt covers the point, or the topic is marked NO GUIDELINE COVERAGE, the verdict must be INSUFFICIENT EVIDENCE.
- If a region was not predicted, say the model did not predict it. Do not say it is absent.
- Use the slice facts for what the overlays show. Colors: red = label 1, green = label 2, yellow = label 3.
- State limitations of automated segmentation and the need for radiologist review and clinical correlation.
- Guideline figures may be shown as images labelled [FIG n]. You may cite them with evidence_type "figure" and fig_ids to say what a figure illustrates and whether the overlay looks consistent with it. Never say a figure proves or confirms the model's segmentation. If no figures are provided, do not use evidence_type "figure".
- The guideline conformance results are computed by code from the MRI and the mask. You may refer to them qualitatively, but never change or contradict them.
- Respond with valid JSON only, in exactly the schema requested."""

TASK_PROMPT = """## TASK
Return ONLY valid JSON with this schema:
{
  "model_derived_finding": "neutral 2-4 sentence summary of which regions the model segmented",
  "claims": [
    {"claim": "one testable statement about the finding or a region",
     "topic": "one of: region_edema, region_non_enhancing_core, region_enhancing_tumor, segmentation_limitations, clinical_correlation, case_pattern, case_specific, other",
     "evidence_type": "guideline | metrics | overlay | figure | rule",
     "doc_ids": [integers, empty unless evidence_type is guideline],
     "fig_ids": [integers, empty unless evidence_type is figure],
     "supporting_quote": "verbatim quote from the cited excerpt, or empty string",
     "verdict": "SUPPORTED | PARTIALLY SUPPORTED | NOT SUPPORTED | INSUFFICIENT EVIDENCE",
     "comment": "one sentence reason"}
  ],
  "visual_observations": "what the overlay slice facts and images show; mention agreement/disagreement with ground truth if present",
  "discrepancies_and_limitations": "specific disagreements, integrity flags, rule-check flags, and limits of the evidence",
  "overall_conclusion": "how well guidelines and images support the model output and what a radiologist should check. Not a diagnosis."
}
Include at least one claim per region (predicted or not) and one on limitations. Keep claims short."""


# =====================================================================
#  STEP 4: PER-CASE REPORT
# =====================================================================
def _cited(c):
    ids = [f"[DOC {d}]" for d in c.get("doc_ids", []) if isinstance(d, int)]
    ids += [f"[FIG {d}]" for d in c.get("fig_ids", []) if isinstance(d, int)]
    return ", ".join(ids) or "-"


def process_case(cfg, case_id, client, doc_chunks, retriever, log=_noop, fig_retriever=None):
    from google.genai import types

    cf = case_files(cfg, case_id)
    case_dir, report_dir = cf["dir"], cf["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path, result_path, rag_file, pred_file = cf["report"], cf["results"], cf["rag"], cf["pred"]
    if not (rag_file.exists() and pred_file.exists()):
        raise FileNotFoundError(f"No inference outputs for {case_id}. Run the inference stage first.")
    rag_features = json.loads(rag_file.read_text(encoding="utf-8"))

    json_patient = rag_features.get("patient")
    if json_patient != case_id:
        raise ValueError(f"Patient mismatch: folder '{case_id}' but rag_features.json says '{json_patient}'. "
                         "Re-run inference for the right patient.")
    log(f"patient ID verified: {case_id}")

    if report_path.exists() and result_path.exists() and not cfg.force_reports:
        newest_input = max(rag_file.stat().st_mtime, pred_file.stat().st_mtime)
        if report_path.stat().st_mtime >= newest_input:
            log("up-to-date report exists, loading saved results")
            return json.loads(result_path.read_text(encoding="utf-8"))["summary"]
        log("inference outputs are newer than the saved report; regenerating")

    pred = load_int(pred_file)
    geo = rag_features.get("geometry", {})
    spacing = tuple(float(x) for x in geo.get("effective_voxel_spacing_mm", (1.0, 1.0, 1.0)))
    axcodes = geo.get("orientation_codes")
    gt_file = cf["label"]
    gt = load_int(gt_file) if gt_file.exists() else None
    if gt is not None and gt.shape != pred.shape:
        raise ValueError(f"Ground-truth shape {gt.shape} differs from prediction {pred.shape}; re-run inference.")
    mri_files = {m: case_dir / f"input_{m}_resized.nii.gz" for m in MODALITY_TOKENS
                 if (case_dir / f"input_{m}_resized.nii.gz").exists()}
    ref_shape = tuple(pred.shape)
    vox_ml = float(np.prod(spacing)) / 1000.0
    geometry_note = ("evaluation in model space (brain crop resized to " + "x".join(map(str, ref_shape)) +
                     "); MRI and ground truth went through the same transforms, labels with nearest-neighbour; "
                     "voxel size = original spacing x crop/resize factor, so mL and mm values are approximate")
    log(f"GT: {gt is not None} | MRI modalities: {list(mri_files) or 'none'} | model grid {ref_shape}")

    vol_labels = sorted(int(x) for x in np.unique(pred))
    predicted = vol_labels
    integrity = []
    json_labels = sorted(int(l) for l in rag_features.get("predicted_labels", []))
    if json_labels != vol_labels:
        integrity.append(f"predicted_labels in JSON {json_labels} differ from labels in the volume {vol_labels}.")
    json_counts = {int(k): int(v) for k, v in rag_features.get("class_voxel_counts", {}).items()}
    for k in vol_labels:
        vc = int((pred == k).sum())
        if k in json_counts and json_counts[k] != vc:
            integrity.append(f"class {k} voxel count in JSON ({json_counts[k]}) differs from volume ({vc}).")
    integrity_ok_msg = "rag_features.json agrees with the prediction volume."
    if not integrity:
        integrity = [integrity_ok_msg]

    metrics = {"per_class": {}, "brats_regions": {}, "code_verdicts": {}}
    if gt is not None:
        for k, n in CLASS_KEYS.items():
            metrics["per_class"][n] = seg_metrics(pred == k, gt == k, spacing, vox_ml)
        metrics["brats_regions"] = {
            "whole_tumor": seg_metrics(pred > 0, gt > 0, spacing, vox_ml),
            "tumor_core": seg_metrics(np.isin(pred, [1, 3]), np.isin(gt, [1, 3]), spacing, vox_ml)}
        for n, m in {**metrics["per_class"], **metrics["brats_regions"]}.items():
            v, why = dice_verdict(cfg, m)
            metrics["code_verdicts"][n] = {"verdict": v, "reason": why}
    else:
        metrics["note"] = "No ground-truth segmentation found; Dice/IoU/HD95 not computed."
        metrics["pred_volumes_ml"] = {CLASS_KEYS[k]: round(float((pred == k).sum()) * vox_ml, 3)
                                      for k in CLASS_KEYS}

    tumor = pred > 0
    lesion = {"n_connected_components": 0}
    if tumor.any():
        comp, n = cc_label(tumor)
        sizes = np.bincount(comp.ravel())[1:]
        cen = np.array(np.nonzero(tumor)).mean(axis=1)
        frac_x = float(cen[0] / (ref_shape[0] - 1))
        lat = "unknown (orientation not verified)"
        if axcodes and axcodes[0] in ("R", "L"):
            right = (frac_x > 0.5) if axcodes[0] == "R" else (frac_x < 0.5)
            lat = "near midline" if abs(frac_x - 0.5) < 0.05 else ("right" if right else "left")
        lesion = {"n_connected_components": int(n),
                  "largest_component_share": round(float(sizes.max() / sizes.sum()), 3),
                  "centroid_voxel": [round(float(c), 1) for c in cen],
                  "approx_laterality": lat + " (approximate: relative to the cropped brain volume and the image orientation metadata)"}
    confidence = prob_confidence(cfg, case_dir, pred)

    checks = []
    if 3 in predicted and 1 not in predicted:
        checks.append("Enhancing tumor predicted without a non-enhancing/necrotic core.")
    if 3 in predicted and 2 not in predicted:
        checks.append("Enhancing tumor predicted without surrounding edema.")
    if set(predicted) <= {0}:
        checks.append("No tumor regions predicted.")
    if lesion.get("n_connected_components", 0) > 3:
        checks.append(f"Prediction is fragmented ({lesion['n_connected_components']} connected components).")
    for n, m in metrics["per_class"].items():
        if m["gt_ml"] > 0 and m["pred_ml"] == 0:
            checks.append(f"Ground truth contains {n} but the model predicted none (missed).")
        if m["gt_ml"] == 0 and m["pred_ml"] > 0:
            checks.append(f"Model predicted {n} but ground truth contains none (possible false positive).")
        if m["dice"] is not None and m["dice"] < cfg.dice_fair:
            checks.append(f"Low agreement for {n} (Dice {m['dice']}).")
    if confidence.get("available"):
        for n in CLASS_KEYS.values():
            c = confidence.get(n)
            if c and c[f"fraction_below_{cfg.low_prob}"] > 0.3:
                checks.append(f"{n}: over 30% of predicted voxels have probability below {cfg.low_prob}.")
    checks = checks or ["No rule-based inconsistencies flagged."]

    region_names = [LABEL_NAMES[l] for l in predicted if l != 0]
    topics, qlog = build_topics(cfg, predicted, metrics, lesion, confidence, region_names)
    if cfg.llm_queries:
        try:
            findings_for_queries = {
                "regions_predicted": region_names,
                "regions_not_predicted": [LABEL_NAMES[l] for l in (1, 2, 3) if l not in predicted],
                "per_region": {k: {"dice": m["dice"], "predicted_ml": m["pred_ml"], "ground_truth_ml": m["gt_ml"],
                                   "volume_diff_pct": m["volume_diff_pct"]}
                               for k, m in (metrics.get("per_class") or {}).items()},
                "lesion_components": lesion.get("n_connected_components", 0),
                "confidence": confidence, "rule_flags": checks}
            for n_, q_ in enumerate(llm_queries(cfg, client, J(findings_for_queries), log), 1):
                topics[f"case_q{n_}"] = {"label": None, "keywords": q_["keywords"], "queries": [q_["query"]]}
                qlog.append({"topic": f"case_q{n_}", "query": q_["query"], "source": "written by Gemini from the findings"})
        except Exception as e:
            log(f"Gemini query writing skipped: {e}")
    log(f"search queries for this case: {len(qlog)}")
    docs, doc_index, topic_docs = [], {}, {}
    for tname, tcfg in topics.items():
        ids = []
        for r in retrieve_topic(cfg, retriever, doc_chunks, tname, tcfg["queries"], tcfg["keywords"]):
            if r["idx"] not in doc_index:
                c = doc_chunks[r["idx"]]
                docs.append({"id": len(docs) + 1, "source": c["source"], "page": c["page"], "chunk_id": c["chunk_id"],
                             "text": c["text"], "dense": round(r["dense"], 3), "tfidf": round(r["tfidf"], 3)})
                doc_index[r["idx"]] = len(docs)
            ids.append(doc_index[r["idx"]])
        topic_docs[tname] = ids
    doc_by_id = {d["id"]: d for d in docs}

    mask = (tumor | (gt > 0)) if gt is not None else tumor
    panels = choose_panels(mask)
    overlay_dir = cf["overlays"]
    overlay_dir.mkdir(exist_ok=True)
    mods = [m for m in cfg.overlay_modalities if m in mri_files] or list(mri_files)[:2]
    overlay_paths, slice_facts = [], []
    for plane, i, title in panels:
        f = {"panel": f"{title} #{i}",
             "prediction_pixels": {CLASS_KEYS[k]: int((slice_of(pred, plane, i) == k).sum()) for k in CLASS_KEYS}}
        if gt is not None:
            f["ground_truth_pixels"] = {CLASS_KEYS[k]: int((slice_of(gt, plane, i) == k).sum()) for k in CLASS_KEYS}
        slice_facts.append(f)
    if panels:
        newest_source = max(pred_file.stat().st_mtime, gt_file.stat().st_mtime if gt is not None else 0.0)
        for m in mods:
            out = overlay_dir / f"{m}_multiplane_overlay.png"
            stale = out.exists() and out.stat().st_mtime < newest_source
            if not out.exists() or cfg.force_overlays or stale:
                img = np.asanyarray(nib.load(str(mri_files[m])).dataobj).astype(np.float32)
                draw_montage(m, img, pred, gt, panels, spacing, out)
            overlay_paths.append(out)

    # ---- guideline conformance: retrieve the standard finding, measure it on the MRI, no LLM involved ----
    mri_arrays = {m: np.asanyarray(nib.load(str(f)).dataobj).astype(np.float32)
                  for m, f in mri_files.items() if m in ("t1n", "t1c", "t2f")}
    conf_rows, conf_sum = run_conformance(retriever.search, doc_chunks, mri_arrays, pred, gt,
                                          min_diff=cfg.conf_min_diff, adj_vox=cfg.conf_adj_vox,
                                          adj_share=cfg.conf_adj_share)
    conf_str = conf_sum["text"]
    log("guideline conformance: " + conf_str)
    conf_text = ("## EVIDENCE 6: Guideline conformance check (computed by code)\n"
                 "Each row is a standard finding stated in the guidelines (sentence retrieved verbatim), tested on this "
                 "patient's MRI and the model's mask. Results are final; refer to them, do not recompute or change them.\n"
                 + J([{k: r[k] for k in ("region", "criterion", "guideline_quote", "measured_model", "measured_gt",
                                         "threshold_text", "result", "gt_passes")} for r in conf_rows]))

    # ---- multimodal retrieval: guideline FIGURES via text->image and overlay image->image search ----
    figs_used = []
    if fig_retriever is not None:
        cand = {}

        def _keep(hits, thr, via):
            for h in hits:
                if h["score"] >= thr and (h["idx"] not in cand or h["score"] > cand[h["idx"]]["score"]):
                    cand[h["idx"]] = {"score": h["score"], "via": via}

        for tname, tcfg in topics.items():
            if tname in ("segmentation_limitations", "clinical_correlation"):
                continue
            if tcfg["label"] is not None and tcfg["label"] not in predicted:
                continue
            _keep(fig_retriever.search_text(tcfg["queries"][0], cfg.fig_top), cfg.fig_min_text, f"text query: {tname}")
        if overlay_paths:
            _keep(fig_retriever.search_image(Image.open(overlay_paths[0]).convert("RGB"), cfg.fig_top),
                  cfg.fig_min_image, "overlay image")
        for n_, (idx_, v_) in enumerate(sorted(cand.items(), key=lambda kv: -kv[1]["score"])[:6], 1):
            m_ = fig_retriever.figs[idx_]
            figs_used.append({"id": n_, "source": m_["source"], "page": m_["page"], "path": m_["path"],
                              "caption": m_.get("caption", ""), "score": round(float(v_["score"]), 3), "via": v_["via"]})
        log(f"figures retrieved: {len(figs_used)}")
    fig_by_id = {f["id"]: f for f in figs_used}
    if figs_used:
        fig_text = ("## EVIDENCE 5: Guideline figures retrieved by cross-modal (CLIP) search\n"
                    "Each is shown as an image labelled [FIG n]. Captions are page text near the figure and may be imprecise.\n"
                    + "\n".join(f"- [FIG {f['id']}] source={f['source']} page={f['page']} caption={f['caption']!r} "
                                f"(score {f['score']}, via {f['via']})" for f in figs_used))
    else:
        fig_text = ('## EVIDENCE 5: Guideline figures\nNo guideline figures were retrieved. '
                    'Do not use evidence_type "figure".')

    features_for_prompt = json.loads(J(rag_features))
    features_for_prompt.get("images", {}).pop("overlays", None)
    for stale_key in ("validation", "output_files", "checkpoint"):
        features_for_prompt.pop(stale_key, None)
    derived = {"labels_in_volume": vol_labels, "geometry_note": geometry_note, "voxel_spacing_mm": spacing,
               "lesion": lesion, "model_probability_confidence": confidence, "integrity_checks": integrity}
    model_finding = {"regions_predicted": region_names,
                     "regions_not_predicted": [LABEL_NAMES[l] for l in (1, 2, 3) if l not in predicted],
                     "automatic_consistency_checks": checks}

    topic_lines = []
    for tname, tcfg in topics.items():
        pred_flag = "" if tcfg["label"] is None else f" (model predicted this region: {'yes' if tcfg['label'] in predicted else 'NO'})"
        ids = topic_docs[tname]
        cov = ("COVERED by " + ", ".join(f"[DOC {i}]" for i in ids)) if ids else "NO GUIDELINE COVERAGE"
        topic_lines.append(f"- {tname}{pred_flag}: {cov}")
    excerpts = "\n\n".join(f"[DOC {d['id']}] source={d['source']} page={d['page']}\n{d['text']}" for d in docs)

    text_parts = [
        "## EVIDENCE 1: Structured measurements and code-derived descriptors\n" + J(features_for_prompt)
        + "\n\nDerived from the volume by code:\n" + J(derived) + "\n\nLabel key: " + J(LABEL_NAMES),
        "## EVIDENCE 2: Quantitative validation (computed by code in model space; see geometry note in Evidence 1)\n"
        + J({"metrics": metrics}),
        "## MODEL FINDING AND AUTOMATIC CHECKS\n" + J(model_finding),
        "## EVIDENCE 3: MRI overlay images\nEach image shows two rows (model prediction, ground truth if available) across "
        "several planes/slices for one modality. Facts computed from the same slices:\n" + J(slice_facts),
        "## EVIDENCE 4: Guideline excerpts\nTopic coverage:\n" + "\n".join(topic_lines) + "\n\nExcerpts:\n"
        + (excerpts or "No relevant excerpts were retrieved."),
    ]
    parts = [types.Part.from_text(text=t) for t in text_parts[:4]]
    for p in overlay_paths:
        parts.append(types.Part.from_text(text=f"Image: {p.name}"))
        parts.append(types.Part.from_bytes(data=to_png_bytes(p), mime_type="image/png"))
    if not overlay_paths:
        parts.append(types.Part.from_text(text="No overlay images are available; state that visual review was not possible."))
    parts.append(types.Part.from_text(text=text_parts[4]))
    parts.append(types.Part.from_text(text=fig_text))
    parts.append(types.Part.from_text(text=conf_text))
    for f in figs_used:
        parts.append(types.Part.from_text(text=f"Image: [FIG {f['id']}]"))
        parts.append(types.Part.from_bytes(data=to_png_bytes(f["path"], 900), mime_type="image/png"))
    text_parts.extend([fig_text, conf_text])
    parts.append(types.Part.from_text(text=TASK_PROMPT))

    log("asking Gemini for the structured report ...")
    raw, resp = call_gemini(client, cfg.model, parts, SYSTEM_PROMPT, json_mode=True, log=log)
    data = parse_json(raw)
    if data is None:
        raw, resp = call_gemini(client, cfg.model,
                                parts + [types.Part.from_text(text="Your previous output was not valid JSON. Return valid JSON only.")],
                                SYSTEM_PROMPT, json_mode=True, log=log)
        data = parse_json(raw)
    if data is None:
        raise RuntimeError("Gemini did not return parseable JSON.")

    log("verifying the model output in code ...")
    verified = []
    for c in data.get("claims", []):
        checks_c, verdict = [], str(c.get("verdict", "")).upper().strip()
        if verdict not in VERDICTS:
            verdict = "INSUFFICIENT EVIDENCE"
            checks_c.append("invalid verdict replaced")
        orig = verdict
        etype = str(c.get("evidence_type", "")).lower()
        topic = str(c.get("topic", "other"))
        if etype == "guideline":
            ids = [i for i in c.get("doc_ids", []) if isinstance(i, int) and i in doc_by_id]
            if topic in topics and not topic_docs.get(topic):
                verdict = "INSUFFICIENT EVIDENCE"
                checks_c.append("no relevant guideline excerpt retrieved for this topic")
            elif not ids:
                verdict = "INSUFFICIENT EVIDENCE"
                checks_c.append("no valid [DOC n] cited")
            else:
                q = str(c.get("supporting_quote", ""))
                if any(quote_in_text(q, doc_by_id[i]["text"]) for i in ids):
                    checks_c.append("quote verified in cited excerpt")
                else:
                    verdict = "INSUFFICIENT EVIDENCE"
                    checks_c.append("quote NOT found in cited excerpt")
        elif etype == "figure":
            fids = [i for i in c.get("fig_ids", []) if isinstance(i, int) and i in fig_by_id]
            if not fids:
                verdict = "INSUFFICIENT EVIDENCE"
                checks_c.append("no valid [FIG n] cited")
            else:
                if verdict == "SUPPORTED":
                    verdict = "PARTIALLY SUPPORTED"
                checks_c.append("figure retrieved by CLIP; whether it matches is the LLM's visual judgement, so capped at partial")
        else:
            checks_c.append("not machine-verified (see code-computed tables)")
        verified.append({**c, "llm_verdict": orig, "final_verdict": verdict, "verification": "; ".join(checks_c)})

    narrative = " ".join(str(data.get(k, "")) for k in
                         ("model_derived_finding", "visual_observations", "discrepancies_and_limitations",
                          "overall_conclusion")) + " " + " ".join(str(c.get("claim", "")) + " " + str(c.get("comment", ""))
                                                                  for c in verified)
    evidence_blob = " ".join(text_parts[:4])
    ev_nums = [float(x) for x in set(NUM_RE.findall(evidence_blob))]
    unmatched = []
    for n in set(NUM_RE.findall(re.sub(r"\[DOC \d+\]", "", narrative))):
        if "." not in n and float(n) <= 10:
            continue
        v = float(n)
        if not any(abs(v - e) <= max(0.01, 0.005 * abs(e)) for e in ev_nums):
            unmatched.append(n)
    dx_hits = sorted(set(m.group(0).lower() for m in DX_RE.finditer(narrative)))

    audit = None
    if cfg.self_audit:
        log("running the self-audit pass ...")
        try:
            audit_prompt = ("Below are the evidence sections and a generated report (JSON). List every statement in the "
                            "report that is NOT supported by the evidence, or that reads as a diagnosis, grade, prognosis "
                            "or treatment advice. You cannot see the images; judge only against the text evidence. "
                            'Return JSON: {"unsupported_statements":[{"statement":"...","reason":"..."}],"summary":"..."}\n\n'
                            + "\n\n".join(text_parts) + "\n\n## REPORT\n" + J(data))
            a_raw, _ = call_gemini(client, cfg.model, [types.Part.from_text(text=audit_prompt)],
                                   "You are a strict fact-checker. Output valid JSON only.",
                                   json_mode=True, temperature=0.0, log=log)
            audit = parse_json(a_raw)
        except Exception as e:
            audit = {"error": str(e)}

    g_claims = [c for c in verified if str(c.get("evidence_type", "")).lower() == "guideline"]
    g_ok = sum(1 for c in g_claims if c["final_verdict"] in ("SUPPORTED", "PARTIALLY SUPPORTED"))
    seg_status = metrics["code_verdicts"].get("whole_tumor", {"verdict": "INSUFFICIENT EVIDENCE",
                                                              "reason": "no ground truth"})
    overall = {"segmentation_vs_ground_truth": seg_status,
               "guideline_claims_verified": f"{g_ok}/{len(g_claims)}",
               "topics_without_guideline_coverage": [t for t, i in topic_docs.items() if not i],
               "rule_flags": [c for c in checks if not c.startswith("No rule-based")],
               "integrity_ok": integrity == [integrity_ok_msg],
               "conformance": conf_str}

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    reg_rows = []
    for n, m in {**metrics["per_class"], **metrics["brats_regions"]}.items():
        v = metrics["code_verdicts"][n]
        reg_rows.append([n, fmt(m["dice"]), fmt(m["iou"]), fmt(m["sensitivity"]), fmt(m["precision"]),
                         fmt(m["hd95_mm"], 1), fmt(m["pred_ml"], 2), fmt(m["gt_ml"], 2), fmt(m["volume_diff_pct"], 1),
                         f"{v['verdict']} ({v['reason']})"])
    metrics_md = (md_table(["Region", "Dice", "IoU", "Sens.", "Prec.", "HD95 mm", "Pred mL", "GT mL", "Vol diff %", "Code verdict"],
                           reg_rows) if reg_rows else f"_{metrics.get('note', 'No metrics.')}_")
    claim_rows = [[i + 1, c.get("topic", ""), c.get("evidence_type", ""), c.get("claim", ""),
                   _cited(c),
                   c["llm_verdict"], c["final_verdict"], c["verification"]] for i, c in enumerate(verified)]
    claims_md = md_table(["#", "Topic", "Evidence", "Claim", "Cited", "LLM verdict", "Final verdict", "Verification"], claim_rows)
    cov_md = md_table(["Topic", "Guideline coverage"],
                      [[t, (", ".join(f"[DOC {i}]" for i in ids) if ids else "NONE")] for t, ids in topic_docs.items()])
    warn = []
    if unmatched:
        warn.append("Numbers in the LLM text not found in the evidence: " + ", ".join(sorted(unmatched)))
    if dx_hits:
        warn.append("Possible diagnostic/prognostic wording to review: " + ", ".join(dx_hits))
    if any("NOT found" in c["verification"] for c in verified):
        warn.append("At least one guideline quote could not be verified; those claims were downgraded.")
    if audit and audit.get("unsupported_statements"):
        warn.append(f"Self-audit flagged {len(audit['unsupported_statements'])} statement(s); see Appendix D.")
    warn_md = "\n".join(f"- {w}" for w in warn) or "- No automatic warnings."
    src_md = "\n".join(f"- [DOC {d['id']}] {d['source']} p.{d['page']} (dense {d['dense']}, tfidf {d['tfidf']})" for d in docs) or "- none"
    overlay_md = "\n".join("- " + str(p) for p in overlay_paths) or "- none"
    conf_md = md_table(["Region", "Standard finding", "What the guideline says", "Model", "Ground truth", "Needs", "Result", "Expert mask passes?"],
                       [[r["region"], r["criterion"],
                         (f'"{r["guideline_quote"]}" ({r["source"]}, p.{r["page"]})' if r["guideline_quote"]
                          else "no sentence in the guideline PDFs states this"),
                         fmt(r["measured_model"]), fmt(r["measured_gt"]), r["threshold_text"],
                         r["result"] + (f" ({r['note']})" if r["note"] else ""), r["gt_passes"]] for r in conf_rows])
    qry_md = md_table(["Topic", "Search query", "How it was made"], [[q["topic"], q["query"], q["source"]] for q in qlog])
    fig_md = "\n".join(f"- [FIG {f['id']}] {f['source']} p.{f['page']} (score {f['score']}, via {f['via']})"
                       for f in figs_used) or "- none (no figures retrieved, or figure retrieval is off)"
    fence = "`" * 3
    seg_v, seg_r = overall["segmentation_vs_ground_truth"]["verdict"], overall["segmentation_vs_ground_truth"]["reason"]
    uncovered = ", ".join(overall["topics_without_guideline_coverage"]) or "none"
    rule_flags = "; ".join(overall["rule_flags"]) or "none"

    final_report = (
        f"# Model-Derived Finding and Guideline-Based Validation\n\n"
        f"**Case:** {case_id}  |  **Generated:** {ts}  |  **LLM:** {cfg.model}\n\n"
        f"> **Research draft, not a clinical report.** The segmentation model outputs regions, not a diagnosis.\n"
        f"> Metrics, verdicts on ground-truth agreement and quote checks below are computed in code;\n"
        f"> narrative text is LLM-generated and must be reviewed by a qualified radiologist with clinical correlation.\n\n"
        f"## 1. Overall status (computed in code)\n"
        f"- Segmentation vs ground truth (whole tumor): **{seg_v}** ({seg_r})\n"
        f"- Guideline conformance (model output vs standard findings): **{overall['conformance']}**\n"
        f"- Guideline claims verified: **{overall['guideline_claims_verified']}**\n"
        f"- Topics with no guideline coverage: {uncovered}\n"
        f"- Rule-based flags: {rule_flags}\n"
        f"- Input integrity: {'; '.join(integrity)}\n\n"
        f"## 2. Model-derived finding\n{data.get('model_derived_finding', '')}\n\n"
        f"## 3. Quantitative validation\n_Geometry: {geometry_note}._\n\n{metrics_md}\n\n"
        f"Lesion descriptors: `{J(lesion, None)}`\n\n"
        f"Model probability confidence: `{J(confidence, None)}`\n\n"
        f"## 4. Guideline conformance: model output vs standard findings\n"
        f"_Each row is a finding the guidelines state (sentence retrieved verbatim). Code measures it on this patient's MRI and the model's mask. "
        f"The ground-truth column shows whether the expert mask passes the same test. No LLM judges this section._\n\n{conf_md}\n\n"
        f"## 5. Claim-by-claim validation\n{claims_md}\n\n"
        f"### Guideline coverage per topic\n{cov_md}\n\n"
        f"## 6. Visual observations\n{data.get('visual_observations', '')}\n\n"
        f"## 7. Discrepancies and limitations\n{data.get('discrepancies_and_limitations', '')}\n\n"
        f"## 8. Overall conclusion (not a diagnosis)\n{data.get('overall_conclusion', '')}\n\n"
        f"## 9. Automatic verification warnings\n{warn_md}\n\n"
        f"## Appendix A: Guideline excerpts used\n{src_md}\n\n"
        f"### Retrieved guideline figures (cross-modal search)\n{fig_md}\n\n"
        f"## Appendix B: Overlay images\n{overlay_md}\n\n"
        f"## Appendix C: Slice facts\n{fence}json\n{J(slice_facts)}\n{fence}\n\n"
        f"## Appendix D: Self-audit (LLM, text evidence only)\n{fence}json\n{J(audit) if audit else 'not run'}\n{fence}\n"
    )
    report_path.write_text(final_report, encoding="utf-8")

    summary = {"case_id": case_id, "n_gt": int(gt is not None),
               "dice_whole_tumor": (metrics["brats_regions"].get("whole_tumor") or {}).get("dice"),
               "dice_tumor_core": (metrics["brats_regions"].get("tumor_core") or {}).get("dice"),
               "dice_edema": (metrics["per_class"].get("edema") or {}).get("dice"),
               "dice_enhancing": (metrics["per_class"].get("enhancing_tumor") or {}).get("dice"),
               "hd95_whole_tumor_mm": (metrics["brats_regions"].get("whole_tumor") or {}).get("hd95_mm"),
               "pred_whole_tumor_ml": round(float(tumor.sum()) * vox_ml, 2),
               "seg_verdict": seg_status["verdict"],
               "guideline_claims_verified": g_ok, "guideline_claims_total": len(g_claims),
               "uncovered_topics": len(overall["topics_without_guideline_coverage"]),
               "rule_flags": len(overall["rule_flags"]), "integrity_ok": overall["integrity_ok"],
               "unmatched_numbers": len(unmatched), "dx_wording_hits": len(dx_hits),
               "figures_retrieved": len(figs_used), "conformance": conf_str, "error": ""}
    result_path.write_text(J({"summary": summary, "metrics": metrics, "overall": overall, "claims": verified,
                              "model_finding": model_finding, "derived": derived, "docs": docs, "audit": audit,
                              "warnings": warn, "llm_output": data, "system_prompt": SYSTEM_PROMPT,
                              "model": cfg.model, "timestamp": ts, "lesion": lesion, "confidence": confidence,
                              "geometry_note": geometry_note, "topic_docs": topic_docs,
                              "figures": figs_used, "queries": qlog, "conformance": conf_rows}), encoding="utf-8")
    log(f"saved: {report_path}")
    return summary


# =====================================================================
#  ORCHESTRATOR
# =====================================================================
STAGES = ["Segmentation", "Guideline text", "Guideline figures", "Retriever", "Report"]


def run_pipeline(cfg, mode="full", log=_noop, stage=_noop):
    """mode: 'full' | 'inference' | 'report'.  stage(index, total, label) is called as each stage starts."""
    t0 = time.time()
    summary = None
    if mode in ("full", "inference"):
        stage(0, len(STAGES), STAGES[0])
        stage_inference(cfg, log)
    if mode in ("full", "report"):
        stage(1, len(STAGES), STAGES[1])
        stage_extract_pdfs(cfg, log)
        stage(2, len(STAGES), STAGES[2])
        fig_retriever = get_figure_retriever(cfg, log)
        stage(3, len(STAGES), STAGES[3])
        doc_chunks, retriever = get_retriever(cfg, log)
        stage(4, len(STAGES), STAGES[4])
        client = make_client(cfg.gemini_api_key)
        summary = process_case(cfg, cfg.patient_id.strip(), client, doc_chunks, retriever, log,
                               fig_retriever=fig_retriever)
    log(f"finished in {time.time() - t0:.0f}s")
    return summary