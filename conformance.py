"""
conformance.py - does the model's output match the STANDARD FINDINGS stated in the guidelines?

For each standard finding (for example "edema is hyperintense on T2-FLAIR"):
  1. RETRIEVAL: search the guideline chunks and pull out the sentence that states it (verbatim, with page).
     If no sentence in your PDFs states it, the finding is NOT counted (no guideline support).
  2. MEASUREMENT: test that finding on this patient's real MRI and the model's mask, in code.
  3. GROUND-TRUTH CHECK: run the same test on the expert mask, so we know the test is fair for this scan.

No LLM judges anything here. Only numpy, scipy and re are needed.
"""
import re

import numpy as np
from scipy.ndimage import distance_transform_edt

CRITERIA = [
    {"id": "edema_flair", "region": "Edema", "kind": "intensity", "label": 2, "modality": "t2f",
     "text": "Edema region is brighter than normal brain on T2-FLAIR",
     "queries": ["peritumoral edema is hyperintense on T2 FLAIR MRI",
                 "FLAIR hyperintensity surrounding a brain tumor"],
     "terms": [["flair", "t2"], ["hyperintens"]]},
    {"id": "enh_contrast", "region": "Enhancing tumor", "kind": "intensity", "label": 3, "modality": "t1c",
     "text": "Enhancing tumor is brighter than normal brain on contrast T1",
     "queries": ["enhancing tumor shows contrast enhancement on T1-weighted MRI after gadolinium",
                 "contrast enhancement and blood-brain barrier disruption in brain tumors"],
     "terms": [["enhanc"], ["contrast", "gadolinium", "t1"]]},
    {"id": "core_vs_enh", "region": "Non-enhancing core", "kind": "core_less",
     "text": "Necrotic or non-enhancing core is darker on contrast T1 than enhancing tumor",
     "queries": ["necrotic tumor core with rim enhancement on MRI",
                 "non-enhancing tumor core and necrosis compared with enhancing tumor"],
     "terms": [["necro", "non-enhancing", "nonenhancing"], ["enhanc"]]},
    {"id": "edema_surrounds", "region": "Edema", "kind": "adjacent",
     "text": "Edema lies around the tumor core",
     "queries": ["peritumoral edema surrounds the enhancing tumor and core",
                 "T2 FLAIR hyperintensity around the tumor mass"],
     "terms": [["edema", "oedema", "flair", "t2"], ["surround", "peritumoral", "around", "adjacent"]]},
]


def find_statement(search_fn, chunks, queries, term_groups, top_n=15, max_chars=300):
    """Best guideline SENTENCE that contains every term group. Verbatim from the chunk, so it cannot be invented."""
    best, seen = None, set()
    for q in queries:
        for r in search_fn(q, top_n):
            if r["idx"] in seen:
                continue
            seen.add(r["idx"])
            c = chunks[r["idx"]]
            for s in re.split(r"(?<=[.!?])\s+", " ".join(c["text"].split())):
                low = s.lower()
                if all(any(t in low for t in g) for g in term_groups):
                    if best is None or r["fused"] > best[0]:
                        best = (r["fused"], s.strip()[:max_chars], c)
    if best is None:
        return None
    return {"quote": best[1], "source": best[2]["source"], "page": best[2]["page"]}


def _measure(c, mri, seg, min_diff, adj_vox, min_vox):
    """Returns (value, why_not_testable). value is None when the test cannot be run."""
    kind = c["kind"]
    if kind == "intensity":
        vol = mri.get(c["modality"])
        if vol is None:
            return None, "MRI volume not available"
        m = seg == c["label"]
        if int(m.sum()) < min_vox:
            return None, f"region absent or under {min_vox} voxels"
        normal = (vol != 0) & (seg == 0)
        if int(normal.sum()) < min_vox:
            return None, "no normal-brain reference"
        return float(vol[m].mean() - vol[normal].mean()), ""
    if kind == "core_less":
        vol = mri.get("t1c")
        if vol is None:
            return None, "MRI volume not available"
        core, enh = seg == 1, seg == 3
        if int(core.sum()) < min_vox or int(enh.sum()) < min_vox:
            return None, "core or enhancing tumor absent (or tiny)"
        return float(vol[enh].mean() - vol[core].mean()), ""
    if kind == "adjacent":
        edema, core = seg == 2, np.isin(seg, [1, 3])
        if int(edema.sum()) < min_vox or int(core.sum()) < min_vox:
            return None, "edema or tumor core absent (or tiny)"
        d = distance_transform_edt(~edema)
        return float((d[core] <= adj_vox).mean()), ""
    return None, "unknown test"


def run_conformance(search_fn, chunks, mri, pred, gt=None, min_diff=0.5, adj_vox=3, adj_share=0.5, min_vox=30):
    rows = []
    for c in CRITERIA:
        stmt = find_statement(search_fn, chunks, c["queries"], c["terms"])
        thr = adj_share if c["kind"] == "adjacent" else min_diff
        thr_text = (f">= {adj_share:.0%} of core within {adj_vox} voxels of edema" if c["kind"] == "adjacent"
                    else f"difference >= {min_diff} SD")
        v_m, why_m = _measure(c, mri, pred, min_diff, adj_vox, min_vox)
        v_g, why_g = (_measure(c, mri, gt, min_diff, adj_vox, min_vox) if gt is not None
                      else (None, "no ground truth"))
        if stmt is None:
            result = "NO GUIDELINE SUPPORT"
        elif v_m is None:
            result = "NOT TESTABLE"
        else:
            result = "CONSISTENT" if v_m >= thr else "INCONSISTENT"
        rows.append({"id": c["id"], "region": c["region"], "criterion": c["text"],
                     "guideline_quote": stmt["quote"] if stmt else "", "source": stmt["source"] if stmt else "",
                     "page": stmt["page"] if stmt else None,
                     "measured_model": None if v_m is None else round(v_m, 3),
                     "measured_gt": None if v_g is None else round(v_g, 3),
                     "threshold_text": thr_text, "result": result,
                     "note": why_m if v_m is None else "",
                     "gt_passes": "n/a" if v_g is None else ("yes" if v_g >= thr else "no")})
    testable = [r for r in rows if r["result"] in ("CONSISTENT", "INCONSISTENT")]
    ok = sum(1 for r in testable if r["result"] == "CONSISTENT")
    return rows, {"consistent": ok, "testable": len(testable),
                  "text": f"{ok}/{len(testable)} consistent" if testable else "n/a"}