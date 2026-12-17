"""
Cerebra - Streamlit front end for the MRI tumor segmentation + guideline validation pipeline.

Run locally:   streamlit run app.py
Setup:         see README.md
"""
import base64
import difflib
import html
import io
import json
import os
import traceback
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

st.set_page_config(page_title="CerebrAI", page_icon="☕", layout="wide", initial_sidebar_state="expanded")

# =====================================================================
#  STYLE
# =====================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&display=swap');

.stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th, .stApp input, .stApp textarea,
.stApp button, .stApp [data-baseweb="select"] div { font-family: 'Hanken Grotesk', sans-serif; }
/* never override the icon font (expander arrows, password eye, etc.) */
[data-testid="stIconMaterial"], span[class*="material-symbols"], .material-icons {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important; }
h1, h2, h3, h4, .cb-title, .cb-brand, .cb-big { font-family: 'Newsreader', Georgia, serif !important; font-weight: 500; letter-spacing: -0.01em; }
h2 { font-size: 1.55rem; margin-top: 1.4rem; }
h3 { font-size: 1.2rem; }

#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"], .stDeployButton { visibility: hidden; }
[data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { visibility: visible !important; display: flex !important; }
[data-testid="stSidebarCollapsedControl"] button, [data-testid="stExpandSidebarButton"] { color: #2E211A; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 4.2rem; padding-bottom: 4rem; max-width: 1280px; }

/* sidebar brand */
.cb-brand { font-size: 2rem; line-height: 1; margin: .2rem 0 .3rem 0; color: #F3E7D8; }
.cb-tag { font-size: .85rem; color: #BFA98F; margin-bottom: 1.1rem; line-height: 1.35; }

/* page header */
.cb-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem;
           border-bottom: 1px solid #D6C4AD; padding-bottom: 1rem; margin-bottom: 1.2rem; }
.cb-title { font-size: 2.3rem; line-height: 1.25; padding-top: .25rem; color: #2E211A; }
.cb-sub { color: #6E5B4C; margin-top: .35rem; font-size: .98rem; max-width: 46rem; }
.cb-chip { background: #2A1C15; color: #F3E7D8; border-radius: 999px; padding: .38rem .95rem; font-size: .85rem; white-space: nowrap; }

/* cards */
.cb-card { background: #FAF6F0; border: 1px solid #DDCCB6; border-radius: 8px; padding: .9rem 1.1rem; height: 100%; min-height: 5.4rem; }
.cb-card .k { color: #7B6652; font-size: .82rem; }
.cb-card .v { font-family: 'Newsreader', Georgia, serif; font-size: 1.35rem; color: #2E211A; margin-top: .1rem; }
.cb-hero { background: #2A1C15; color: #F3E7D8; border-radius: 10px; padding: 1.5rem 1.7rem; height: 100%; }
.cb-hero .k { color: #BFA98F; font-size: .9rem; }
.cb-big { font-size: 4.2rem; line-height: 1; margin: .35rem 0 .7rem 0; color: #F6EBDD; }
.cb-hero .why { color: #CDB89F; font-size: .88rem; margin-top: .7rem; line-height: 1.4; }

.cb-badge { display: inline-block; border-radius: 4px; padding: .18rem .6rem; font-size: .8rem; font-weight: 600; }
.b-ok { background: #DDE7D3; color: #3F5A31; }
.b-mid { background: #F1E2BE; color: #7A5A12; }
.b-bad { background: #EBCFC8; color: #7E2F22; }
.b-na { background: #E3DAD0; color: #5E5046; }

/* streamlit widgets */
[data-testid="stMetric"] { background: #FAF6F0; border: 1px solid #DDCCB6; border-radius: 8px; padding: .8rem 1rem; }
[data-testid="stMetricValue"] { font-family: 'Newsreader', Georgia, serif; font-weight: 500; }
[data-testid="stMetricLabel"] p { color: #7B6652; }
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid #D6C4AD; }
.stTabs [data-baseweb="tab"] { padding: .5rem 0; font-size: 1rem; }
.stButton > button, .stDownloadButton > button { border-radius: 6px; border: 1px solid #7B5A44; font-weight: 500; }
.stButton > button[kind="primary"] { background: #5B3F2E; border-color: #5B3F2E; color: #FBF4EA; }
.stButton > button[kind="primary"]:hover { background: #3F2A1E; border-color: #3F2A1E; color: #FFF; }
[data-testid="stExpander"] { border: 1px solid #DDCCB6; border-radius: 8px; background: #FAF6F0; }
[data-testid="stMarkdownContainer"] table { display: block; overflow-x: auto; font-size: .82rem; }
[data-testid="stMarkdownContainer"] th { background: #E9DDCD; }
[data-testid="stMarkdownContainer"] blockquote { border-left: 3px solid #B58B5A; background: #F1E7DA; padding: .6rem 1rem; }
[data-testid="stSidebar"] hr { border-color: #4A372B; }
.cb-foot { color: #8B7866; font-size: .8rem; margin-top: 2.5rem; }

/* sidebar expanders: dark, not white boxes */
[data-testid="stSidebar"] [data-testid="stExpander"] { background: transparent; border: 1px solid #4A372B; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary p { color: #EADFD1; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover { background: #3A2A20; }
"""
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)

VERDICT_CLASS = {"SUPPORTED": "b-ok", "PARTIALLY SUPPORTED": "b-mid", "NOT SUPPORTED": "b-bad",
                 "INSUFFICIENT EVIDENCE": "b-na"}
VERDICT_CELL = {"SUPPORTED": ("#DDE7D3", "#3F5A31"), "PARTIALLY SUPPORTED": ("#F1E2BE", "#7A5A12"),
                "NOT SUPPORTED": ("#EBCFC8", "#7E2F22"), "INSUFFICIENT EVIDENCE": ("#E3DAD0", "#5E5046")}
REGION_NAMES = {"non_enhancing_core": "Non-enhancing core", "edema": "Edema", "enhancing_tumor": "Enhancing tumor",
                "whole_tumor": "Whole tumor", "tumor_core": "Tumor core"}
LABEL_TEXT = {1: "Non-enhancing core", 2: "Edema", 3: "Enhancing tumor"}
SEG_CMAP = ListedColormap(["none", "#D9534F", "#5CB85C", "#F0C040"])
AGREE_CMAP = ListedColormap(["none", "#6FAF6B", "#4C8BB8", "#D9534F"])


def badge(verdict):
    return f"<span class='cb-badge {VERDICT_CLASS.get(verdict, 'b-na')}'>{html.escape(str(verdict).title())}</span>"


def style_verdicts(df, cols):
    def paint(v):
        bg, fg = VERDICT_CELL.get(str(v), ("#FFFFFF", "#2E211A"))
        return f"background-color:{bg};color:{fg}"
    s = df.style
    fn = getattr(s, "map", None) or s.applymap
    return fn(paint, subset=cols)


# =====================================================================
#  ENGINE + DATA HELPERS
# =====================================================================
@st.cache_resource(show_spinner="Warming up the engine ...")
def engine():
    import pipeline
    return pipeline


@st.cache_data(ttl=20, show_spinner=False)
def patients_for(base_dir, root_name):
    P = engine()
    return P.list_patients(P.Config(base_dir=base_dir, patient_root_name=root_name))


@st.cache_data(show_spinner=False)
def read_vol(path, mtime):
    return np.asanyarray(nib.load(path).dataobj).astype(np.float32)


@st.cache_data(show_spinner=False)
def read_json(path, mtime):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_results(cf):
    if cf["results"].exists() and cf["report"].exists():
        return read_json(str(cf["results"]), cf["results"].stat().st_mtime)
    return None


def default_key():
    k = os.environ.get("GEMINI_API_KEY", "")
    if not k:
        try:
            k = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            k = ""
    return k


# =====================================================================
#  SIDEBAR
# =====================================================================
P = engine()
DEFAULT_BASE = os.environ.get("CEREBRA_BASE_DIR", str(Path(__file__).resolve().parent / "data"))

with st.sidebar:
    st.markdown("<div class='cb-brand'>CerebrAI</div>"
                "<div class='cb-tag'>Tumor segmentation, checked against ground truth and guidelines.</div>",
                unsafe_allow_html=True)

    base_dir = st.text_input("Project folder", value=DEFAULT_BASE,
                             help="The folder that holds the checkpoint, medical_documents and the patient data.")
    base_ok = Path(base_dir).is_dir()
    if not base_ok:
        st.warning("Folder not found. Create it or point this at your data folder (see the README).")

    with st.expander("Paths"):
        checkpoint_name = st.text_input("Checkpoint file", value="best_brats_ssa.pt")
        patient_root = st.text_input("Patient data folder", value="BraTS-Africa")
        dir_override = st.text_input("Patient folder override", value="",
                                     help="Full path to one patient folder, if automatic search fails.")

    patients = patients_for(base_dir, patient_root) if base_ok else []
    status = {p["patient_id"]: ("report ready" if p["reported"] else "segmented" if p["inferred"] else "new")
              for p in patients}
    canon = {k.lower(): k for k in status}
    BROWSE = "Browse the list"

    def _pick_patient():
        v = st.session_state.get("pid_pick", BROWSE)
        if v != BROWSE:
            st.session_state["pid_input"] = v

    pid_raw = st.text_input("Patient ID", key="pid_input", placeholder="e.g. BraTS-SSA-00204-000",
                            help="Type the patient folder name, or pick one from the list below.").strip()
    pid_raw = canon.get(pid_raw.lower(), pid_raw)
    if status:
        st.selectbox("Or browse the list", [BROWSE] + list(status), key="pid_pick", on_change=_pick_patient,
                     format_func=lambda x: x if x == BROWSE else f"{x}  ({status[x]})")
    pid_valid = bool(pid_raw) and (pid_raw in status or bool(dir_override.strip()))
    pid_msg = ""
    if pid_raw and not pid_valid:
        near = [i for i in status if pid_raw.lower() in i.lower()] or difflib.get_close_matches(
            pid_raw, list(status), n=3, cutoff=0.6)
        pid_msg = (f"No patient folder named '{pid_raw}' was found."
                   + (" Did you mean: " + ", ".join(near[:3]) + "?" if near else ""))
        st.caption(pid_msg)
    elif pid_valid and pid_raw in status:
        st.caption(f"Found ({status[pid_raw]}).")
    pid = pid_raw if pid_valid else ""

    api_key = st.text_input("Gemini API key", value=default_key(), type="password",
                            help="Needed for the report. Read from GEMINI_API_KEY or Streamlit secrets when set.")

    with st.expander("Run options"):
        rerun_inf = st.checkbox("Re-run the model even if outputs exist", value=False)
        force_rep = st.checkbox("Regenerate the report even if one exists", value=False)
        self_audit = st.checkbox("Self-audit pass", value=True, help="A second model pass that hunts for unsupported statements.")
        use_emb = st.checkbox("Semantic retrieval (embeddings)", value=True)
        model = st.selectbox("Gemini model", ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"])
        overlays = st.multiselect("Overlay modalities in the report", P.MODALITIES, default=["t1c", "t2f"])

    with st.expander("Thresholds"):
        dice_good = st.slider("Dice counted as good", 0.5, 1.0, 0.80, 0.01)
        dice_fair = st.slider("Dice counted as fair", 0.1, 0.9, 0.50, 0.01)
        low_prob = st.slider("Low-confidence voxel below", 0.3, 0.95, 0.60, 0.01)
        dense_min = st.slider("Minimum excerpt similarity", 0.10, 0.60, 0.30, 0.01)
        per_topic = st.slider("Excerpts per topic", 1, 4, 2)

    st.divider()
    try:
        import torch
        dev = f"GPU, {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU only"
    except Exception:
        dev = "unknown"
    ckpt_ok = (Path(base_dir) / checkpoint_name).exists()
    st.caption(f"Compute: {dev}")
    st.caption("Checkpoint: " + ("found" if ckpt_ok else "not found"))
    st.caption(f"Pipeline {P.PIPELINE_VERSION}")

if dice_fair >= dice_good:
    st.sidebar.error("The fair threshold must be lower than the good threshold.")

cfg = P.Config(base_dir=base_dir, patient_id=pid, checkpoint_name=checkpoint_name, patient_root_name=patient_root,
               patient_dir_override=dir_override, rerun_inference=rerun_inf, force_reports=force_rep,
               force_overlays=force_rep, model=model, use_embeddings=use_emb, per_topic=per_topic,
               dense_min=dense_min, dice_good=dice_good, dice_fair=dice_fair, low_prob=low_prob,
               overlay_modalities=tuple(overlays), self_audit=self_audit, gemini_api_key=api_key)
cf = P.case_files(cfg, pid) if pid else None

# =====================================================================
#  HEADER
# =====================================================================
st.markdown(
    "<div class='cb-head'><div><div class='cb-title'>Tumor segmentation review</div>"
    "<div class='cb-sub'>Segment a scan, compare it with the ground truth, check the claims against your guideline "
    "PDFs, and keep a report you can download.</div></div>"
    f"<div class='cb-chip'>{html.escape(pid) if pid else 'No patient selected'}</div></div>",
    unsafe_allow_html=True)

tab_run, tab_view, tab_metrics, tab_report, tab_evidence, tab_cases = st.tabs(
    ["Run", "Scan viewer", "Metrics", "Report", "Evidence", "Cases"])


# =====================================================================
#  SHARED RENDERERS
# =====================================================================
def headline(res):
    s, ov = res["summary"], res["overall"]
    seg = ov["segmentation_vs_ground_truth"]
    dice = s.get("dice_whole_tumor")
    left, right = st.columns([1.15, 2])
    with left:
        big = f"{dice:.2f}" if isinstance(dice, (int, float)) else "n/a"
        st.markdown(
            f"<div class='cb-hero'><div class='k'>Whole-tumor Dice against ground truth</div>"
            f"<div class='cb-big'>{big}</div>{badge(seg['verdict'])}"
            f"<div class='why'>{html.escape(seg['reason'])}</div></div>", unsafe_allow_html=True)
    with right:
        a, b, c = st.columns(3)
        a.metric("Tumor core Dice", fmt_num(s.get("dice_tumor_core")))
        b.metric("Edema Dice", fmt_num(s.get("dice_edema")))
        c.metric("Enhancing Dice", fmt_num(s.get("dice_enhancing")))
        d, e, f = st.columns(3)
        d.metric("HD95 (mm)", fmt_num(s.get("hd95_whole_tumor_mm"), 1))
        e.metric("Guideline claims verified", ov["guideline_claims_verified"])
        f.metric("Rule flags", len(ov["rule_flags"]))
        st.caption("Volumes and distances are measured on the model grid, so they are approximate. "
                   + ("Input integrity check passed." if ov["integrity_ok"] else "Input integrity check raised a flag, see the Evidence tab."))


def fmt_num(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


@st.cache_data(show_spinner=False)
def build_html(report_path, mtime, overlay_paths, title):
    md_text = Path(report_path).read_text(encoding="utf-8")
    try:
        import markdown
        body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    except Exception:
        body = "<pre>" + html.escape(md_text) + "</pre>"
    figs = ""
    for p in overlay_paths:
        b64 = base64.b64encode(Path(p).read_bytes()).decode()
        figs += f"<figure><img src='data:image/png;base64,{b64}' alt='{html.escape(Path(p).name)}'/><figcaption>{html.escape(Path(p).name)}</figcaption></figure>"
    css = ("body{font-family:Georgia,serif;background:#F6F0E7;color:#2E211A;max-width:980px;margin:2.5rem auto;padding:0 1.2rem;line-height:1.6}"
           "h1,h2,h3{font-weight:500}h1{border-bottom:1px solid #D6C4AD;padding-bottom:.5rem}"
           "table{border-collapse:collapse;font-size:.82rem;display:block;overflow-x:auto}th,td{border:1px solid #D6C4AD;padding:.35rem .55rem;text-align:left}"
           "th{background:#E9DDCD}blockquote{border-left:3px solid #B58B5A;background:#F1E7DA;margin:1rem 0;padding:.5rem 1rem}"
           "code,pre{background:#EDE2D3;border-radius:4px;font-size:.8rem}pre{padding:.8rem;overflow-x:auto}"
           "figure{margin:1.2rem 0}img{max-width:100%}figcaption{font-size:.8rem;color:#7B6652}")
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{css}</style></head><body>{body}<h2>Overlay images</h2>{figs}</body></html>").encode("utf-8")


def build_zip(cf, pid):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(cf["report"], f"{pid}_report.md")
        z.write(cf["results"], f"{pid}_results.json")
        if cf["overlays"].exists():
            for p in sorted(cf["overlays"].glob("*.png")):
                z.write(p, f"overlays/{p.name}")
    return buf.getvalue()


# =====================================================================
#  TAB: RUN
# =====================================================================
with tab_run:
    if not pid:
        st.info(pid_msg or "Type a patient ID in the sidebar, or browse the list, to begin.")
    else:
        c1, c2, c3 = st.columns(3)
        for col, key, val in (
                (c1, "Segmentation", "Done" if cf["rag"].exists() else "Not run yet"),
                (c2, "Report", "Ready" if cf["report"].exists() else "Not generated yet"),
                (c3, "Ground truth", ("Available" if cf["label"].exists() else "Not found") if cf["rag"].exists() else "After segmentation")):
            col.markdown(f"<div class='cb-card'><div class='k'>{key}</div><div class='v'>{val}</div></div>",
                         unsafe_allow_html=True)
        st.write("")
        mode = st.radio("What to run", ["full", "inference", "report"], horizontal=True,
                        format_func={"full": "Full pipeline", "inference": "Segmentation only",
                                     "report": "Report only"}.get)
        st.caption({"full": "Segments the scan, then builds the validated report.",
                    "inference": "Runs the model and saves the masks. No API key needed.",
                    "report": "Uses saved segmentation outputs and builds a fresh report."}[mode])
        go = st.button("Run", type="primary", disabled=not base_ok or dice_fair >= dice_good)

        if go:
            if mode != "inference" and not api_key:
                st.warning("Add a Gemini API key in the sidebar to build the report.")
            else:
                lines = []
                box = st.status("Working ...", expanded=True)
                bar = box.progress(0.0, text="Starting")
                log_area = box.empty()

                def log(msg):
                    lines.append(str(msg))
                    log_area.code("\n".join(lines[-12:]), language=None)

                def stage(i, n, label):
                    bar.progress(i / n, text=f"{label}  (step {i + 1} of {n})")

                try:
                    P.run_pipeline(cfg, mode, log, stage)
                    bar.progress(1.0, text="Done")
                    box.update(label="Finished", state="complete", expanded=False)
                    patients_for.clear()
                    st.toast("Finished. Your results are in the other tabs.")
                except Exception as e:
                    box.update(label="Stopped with an error", state="error", expanded=True)
                    st.error(str(e))
                    with st.expander("Technical details"):
                        st.code(traceback.format_exc(), language=None)

        res = load_results(cf)
        if res:
            st.markdown("## Latest result")
            headline(res)
            st.write("")
            html_bytes = build_html(str(cf["report"]), cf["report"].stat().st_mtime,
                                    tuple(str(p) for p in sorted(cf["overlays"].glob("*.png"))) if cf["overlays"].exists() else (),
                                    f"{pid} report")
            d1, d2, _ = st.columns([1, 1, 2])
            d1.download_button("Download report", data=cf["report"].read_bytes(), file_name=f"{pid}_report.md",
                               mime="text/markdown", key="dl_md_run")
            d2.download_button("Download as web page", data=html_bytes, file_name=f"{pid}_report.html",
                               mime="text/html", key="dl_html_run")


# =====================================================================
#  TAB: SCAN VIEWER
# =====================================================================
with tab_view:
    if not pid or not cf["pred"].exists():
        st.info("Run the segmentation for this patient to browse its slices.")
    else:
        rag = read_json(str(cf["rag"]), cf["rag"].stat().st_mtime)
        spacing = rag.get("geometry", {}).get("effective_voxel_spacing_mm", [1, 1, 1])
        pred = read_vol(str(cf["pred"]), cf["pred"].stat().st_mtime).astype(np.int16)
        gt = read_vol(str(cf["label"]), cf["label"].stat().st_mtime).astype(np.int16) if cf["label"].exists() else None
        mods = [m for m in P.MODALITIES if (cf["dir"] / f"input_{m}_resized.nii.gz").exists()]
        if not mods:
            st.warning("No resized MRI volumes were saved for this patient.")
        else:
            k1, k2, k3, k4 = st.columns([1.3, 1, 1, 1.3])
            plane = k1.radio("Plane", ["axial", "coronal", "sagittal"], horizontal=True, format_func=str.title)
            modality = k2.selectbox("Modality", mods, index=mods.index("t1c") if "t1c" in mods else 0)
            opacity = k3.slider("Overlay strength", 0.1, 1.0, 0.5, 0.05)
            views = ["Prediction"] + (["Ground truth", "Side by side", "Agreement"] if gt is not None else [])
            view = k4.selectbox("View", views, index=0)
            classes = st.multiselect("Regions shown", [1, 2, 3], default=[1, 2, 3], format_func=LABEL_TEXT.get,
                                     disabled=view == "Agreement")

            axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
            n = pred.shape[axis]
            mask_all = (pred > 0) | ((gt > 0) if gt is not None else False)
            other = tuple(a for a in range(3) if a != axis)
            best = int(mask_all.sum(axis=other).argmax()) if mask_all.any() else n // 2
            skey = f"slice_{plane}_{pid}"
            if skey not in st.session_state:
                st.session_state[skey] = best
            s1, s2 = st.columns([4, 1.4])
            idx = s1.slider("Slice", 0, n - 1, key=skey)
            s2.write("")
            s2.button("Largest tumor slice", on_click=lambda: st.session_state.__setitem__(skey, best))

            vol = read_vol(str(cf["dir"] / f"input_{modality}_resized.nii.gz"),
                           (cf["dir"] / f"input_{modality}_resized.nii.gz").stat().st_mtime)
            nz = vol[vol != 0]
            lo, hi = (np.percentile(nz, 1), np.percentile(nz, 99)) if nz.size else (0, 1)
            asp = {"axial": spacing[1] / spacing[0], "coronal": spacing[2] / spacing[0],
                   "sagittal": spacing[2] / spacing[1]}[plane]

            def sl(v):
                return np.rot90(P.slice_of(v, plane, idx))

            panels = []
            if view in ("Prediction", "Side by side"):
                s = sl(pred)
                panels.append(("Prediction", np.where(np.isin(s, classes), s, 0), SEG_CMAP))
            if view in ("Ground truth", "Side by side"):
                s = sl(gt)
                panels.append(("Ground truth", np.where(np.isin(s, classes), s, 0), SEG_CMAP))
            if view == "Agreement":
                p_, g_ = sl(pred) > 0, sl(gt) > 0
                panels.append(("Agreement", np.where(p_ & g_, 1, np.where(g_, 2, np.where(p_, 3, 0))), AGREE_CMAP))

            fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.8), squeeze=False)
            fig.patch.set_facecolor("#1E1410")
            for ax, (title, seg, cmap) in zip(axes[0], panels):
                ax.set_facecolor("#1E1410")
                ax.imshow(sl(vol), cmap="gray", vmin=lo, vmax=hi, aspect=asp)
                ax.imshow(np.ma.masked_where(seg == 0, seg), cmap=cmap, vmin=0, vmax=3, alpha=opacity,
                          aspect=asp, interpolation="nearest")
                ax.set_title(f"{title}, slice {idx}", color="#EADFD1", fontsize=10)
                ax.axis("off")
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)

            if view == "Agreement":
                st.markdown("<span class='cb-badge b-ok'>Both agree</span> &nbsp; "
                            "<span class='cb-badge' style='background:#D5E4EF;color:#26506E'>Missed by the model</span> &nbsp; "
                            "<span class='cb-badge b-bad'>Added by the model</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span class='cb-badge' style='background:#F3D3D1;color:#7E2F22'>Non-enhancing core</span> &nbsp; "
                            "<span class='cb-badge' style='background:#D6EBD6;color:#2F5A2F'>Edema</span> &nbsp; "
                            "<span class='cb-badge' style='background:#F8EBC0;color:#6E5410'>Enhancing tumor</span>",
                            unsafe_allow_html=True)
            st.caption("The model sees a cropped, resized brain volume, so these are model-space slices rather than the original scan geometry.")


# =====================================================================
#  TAB: METRICS
# =====================================================================
with tab_metrics:
    res = load_results(cf) if pid else None
    if not res:
        st.info("Build a report for this patient to see its metrics.")
    else:
        m = res["metrics"]
        if not m.get("per_class"):
            st.warning(m.get("note", "No ground truth was found for this patient."))
            vols = m.get("pred_volumes_ml", {})
            cols = st.columns(max(len(vols), 1))
            for col, (k, v) in zip(cols, vols.items()):
                col.metric(f"{REGION_NAMES.get(k, k)} (mL)", f"{v:.2f}")
        else:
            rows = []
            for k, v in {**m["per_class"], **m["brats_regions"]}.items():
                verdict = m["code_verdicts"][k]
                rows.append({"Region": REGION_NAMES.get(k, k), "Dice": v["dice"], "IoU": v["iou"],
                             "Sensitivity": v["sensitivity"], "Precision": v["precision"], "HD95 (mm)": v["hd95_mm"],
                             "Predicted mL": v["pred_ml"], "Ground truth mL": v["gt_ml"],
                             "Volume difference %": v["volume_diff_pct"], "Verdict": verdict["verdict"],
                             "Why": verdict["reason"]})
            df = pd.DataFrame(rows)
            st.markdown("### Agreement with ground truth")
            st.dataframe(style_verdicts(df, ["Verdict"]), hide_index=True, use_container_width=True,
                         column_config={"Dice": st.column_config.ProgressColumn("Dice", min_value=0, max_value=1, format="%.3f"),
                                        "IoU": st.column_config.NumberColumn(format="%.3f"),
                                        "Sensitivity": st.column_config.NumberColumn(format="%.3f"),
                                        "Precision": st.column_config.NumberColumn(format="%.3f")})
            st.markdown("### Dice by region")
            st.bar_chart(df.set_index("Region")["Dice"].fillna(0), color="#7B5A44")

        left, right = st.columns(2)
        with left:
            st.markdown("### Model confidence")
            conf = res.get("confidence", {})
            if conf.get("available"):
                crow = [{"Region": REGION_NAMES.get(k, k), "Mean probability": v["mean_probability"],
                         f"Share below {cfg.low_prob}": v[f"fraction_below_{cfg.low_prob}"] if f"fraction_below_{cfg.low_prob}" in v else next((x for kk, x in v.items() if kk.startswith("fraction_below")), None)}
                        for k, v in conf.items() if isinstance(v, dict)]
                st.dataframe(pd.DataFrame(crow), hide_index=True, use_container_width=True)
                st.caption("Shares use the low-confidence threshold the report was generated with.")
            else:
                st.caption(conf.get("note", "Probability maps were not available."))
        with right:
            st.markdown("### Lesion")
            les = res.get("lesion", {})
            if les.get("n_connected_components"):
                st.write(f"Connected components: **{les['n_connected_components']}**")
                st.write(f"Largest component share: **{les['largest_component_share']}**")
                st.write(f"Approximate side: **{les['approx_laterality'].split(' (')[0]}**")
            else:
                st.caption("No tumor regions were predicted.")

        flags = res["overall"]["rule_flags"]
        st.markdown("### Rule checks")
        if flags:
            for f in flags:
                st.markdown(f"- {f}")
        else:
            st.caption("No rule-based inconsistencies flagged.")


# =====================================================================
#  TAB: REPORT
# =====================================================================
with tab_report:
    res = load_results(cf) if pid else None
    if not res:
        st.info("No report yet for this patient. Open Run and choose Full pipeline.")
    else:
        ovl = tuple(str(p) for p in sorted(cf["overlays"].glob("*.png"))) if cf["overlays"].exists() else ()
        html_bytes = build_html(str(cf["report"]), cf["report"].stat().st_mtime, ovl, f"{pid} report")
        a, b, c, d = st.columns(4)
        a.download_button("Markdown", data=cf["report"].read_bytes(), file_name=f"{pid}_report.md",
                          mime="text/markdown", use_container_width=True, key="dl_md")
        b.download_button("Web page", data=html_bytes, file_name=f"{pid}_report.html", mime="text/html",
                          use_container_width=True, key="dl_html")
        c.download_button("Data (JSON)", data=cf["results"].read_bytes(), file_name=f"{pid}_results.json",
                          mime="application/json", use_container_width=True, key="dl_json")
        d.download_button("Everything (ZIP)", data=build_zip(cf, pid), file_name=f"{pid}_bundle.zip",
                          mime="application/zip", use_container_width=True, key="dl_zip")
        st.caption("The web page opens in any browser and prints cleanly to PDF.")
        st.write("")
        with st.container(border=True):
            st.markdown(cf["report"].read_text(encoding="utf-8"))
        if ovl:
            st.markdown("### Overlay images")
            for p in ovl:
                st.image(p, caption=Path(p).name)


# =====================================================================
#  TAB: EVIDENCE
# =====================================================================
with tab_evidence:
    res = load_results(cf) if pid else None
    if not res:
        st.info("Build a report for this patient to inspect its evidence.")
    else:
        claims = res.get("claims", [])
        st.markdown("### Claims and how they were checked")
        if claims:
            cdf = pd.DataFrame([{"Topic": c.get("topic", ""), "Evidence": c.get("evidence_type", ""),
                                 "Claim": c.get("claim", ""),
                                 "Cited": ", ".join(f"DOC {d}" for d in c.get("doc_ids", []) if isinstance(d, int)) or "none",
                                 "Model said": c["llm_verdict"], "Final": c["final_verdict"],
                                 "Check": c["verification"]} for c in claims])
            pick = st.multiselect("Show verdicts", list(VERDICT_CELL), default=list(VERDICT_CELL))
            cdf = cdf[cdf["Final"].isin(pick)]
            st.dataframe(style_verdicts(cdf, ["Model said", "Final"]), hide_index=True, use_container_width=True)
            downgraded = sum(1 for c in claims if c["llm_verdict"] != c["final_verdict"])
            st.caption(f"{downgraded} claim(s) were downgraded because a citation or quote could not be verified in the excerpt.")

        st.markdown("### Guideline coverage")
        td = res.get("topic_docs", {})
        if td:
            st.dataframe(pd.DataFrame([{"Topic": t, "Excerpts": ", ".join(f"DOC {i}" for i in ids) or "none"}
                                       for t, ids in td.items()]), hide_index=True, use_container_width=True)

        st.markdown("### Excerpts used")
        for d in res.get("docs", []):
            with st.expander(f"DOC {d['id']}  {d['source']}, page {d['page']}"):
                st.write(d["text"])
                st.caption(f"Semantic similarity {d['dense']}, keyword similarity {d['tfidf']}")

        st.markdown("### Warnings")
        if res.get("warnings"):
            for w in res["warnings"]:
                st.markdown(f"- {w}")
        else:
            st.caption("No automatic warnings.")

        audit = res.get("audit")
        if audit:
            st.markdown("### Self-audit")
            if audit.get("error"):
                st.caption("The self-audit pass failed: " + audit["error"])
            else:
                st.write(audit.get("summary", ""))
                for u in audit.get("unsupported_statements", []):
                    st.markdown(f"- **{u.get('statement', '')}**  \n  {u.get('reason', '')}")


# =====================================================================
#  TAB: CASES
# =====================================================================
@st.cache_data(ttl=30, show_spinner=False)
def all_summaries(base_dir, root_name):
    Pm = engine()
    c = Pm.Config(base_dir=base_dir, patient_root_name=root_name)
    out = []
    for p in Pm.list_patients(c):
        if p["reported"]:
            f = Pm.case_files(c, p["patient_id"])
            try:
                out.append(json.loads(f["results"].read_text(encoding="utf-8"))["summary"])
            except Exception:
                pass
    return out


with tab_cases:
    sums = all_summaries(base_dir, patient_root) if base_ok else []
    if not sums:
        st.info("Cases with a finished report will be listed here.")
    else:
        sdf = pd.DataFrame(sums).drop(columns=["error"], errors="ignore")
        st.markdown(f"### {len(sdf)} case(s) with a report")
        st.dataframe(style_verdicts(sdf, ["seg_verdict"]) if "seg_verdict" in sdf else sdf, hide_index=True,
                     use_container_width=True)
        num = sdf[[c for c in ["dice_whole_tumor", "dice_tumor_core", "dice_edema", "dice_enhancing",
                               "hd95_whole_tumor_mm", "pred_whole_tumor_ml"] if c in sdf]].apply(pd.to_numeric, errors="coerce")
        if len(num.dropna(how="all")):
            st.markdown("### Across cases")
            st.dataframe(num.agg(["count", "mean", "std", "min", "max"]).round(3), use_container_width=True)
        st.download_button("Download summary (CSV)", data=sdf.to_csv(index=False).encode("utf-8"),
                           file_name="validation_summary.csv", mime="text/csv")

st.markdown("<div class='cb-foot'>Research tool. The model outputs segmentations, not diagnoses. "
            "Every report needs review by a qualified radiologist with clinical correlation.</div>",
            unsafe_allow_html=True)