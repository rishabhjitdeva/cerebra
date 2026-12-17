# Model-Derived Finding and Guideline-Based Validation

**Case:** BraTS-SSA-00010-000  |  **Generated:** 2026-11-02 10:04  |  **LLM:** gemini-2.5-flash

> **Research draft, not a clinical report.** The segmentation model outputs regions, not a diagnosis.
> Metrics, verdicts on ground-truth agreement and quote checks below are computed in code;
> narrative text is LLM-generated and must be reviewed by a qualified radiologist with clinical correlation.

## 1. Overall status (computed in code)
- Segmentation vs ground truth (whole tumor): **SUPPORTED** (Dice 0.9137 >= 0.8)
- Guideline conformance (model output vs standard findings): **3/3 consistent**
- Guideline claims verified: **3/7**
- Topics with no guideline coverage: none
- Rule-based flags: Enhancing tumor predicted without a non-enhancing/necrotic core.; Ground truth contains non_enhancing_core but the model predicted none (missed).; Low agreement for non_enhancing_core (Dice 0.0).; edema: over 30% of predicted voxels have probability below 0.6.; enhancing_tumor: over 30% of predicted voxels have probability below 0.6.
- Input integrity: rag_features.json agrees with the prediction volume.

## 2. Model-derived finding
The automated segmentation model predicted peritumoral edema (label 2, green) and enhancing tumor (label 3, yellow) for patient BraTS-SSA-00010-000. It did not predict any non-enhancing tumor core (label 1, red), despite its presence in the ground truth.

## 3. Quantitative validation
_Geometry: evaluation in model space (brain crop resized to 96x96x64); MRI and ground truth went through the same transforms, labels with nearest-neighbour; voxel size = original spacing x crop/resize factor, so mL and mm values are approximate._

| Region | Dice | IoU | Sens. | Prec. | HD95 mm | Pred mL | GT mL | Vol diff % | Code verdict |
|---|---|---|---|---|---|---|---|---|---|
| non_enhancing_core | 0.000 | 0.000 | 0.000 | n/a | n/a | 0.00 | 41.21 | -100.0 | NOT SUPPORTED (present in ground truth but not predicted (missed)) |
| edema | 0.640 | 0.470 | 0.804 | 0.531 | 8.8 | 105.50 | 69.65 | 51.5 | PARTIALLY SUPPORTED (Dice 0.6396 between 0.5 and 0.8) |
| enhancing_tumor | 0.690 | 0.526 | 0.825 | 0.593 | 4.6 | 73.24 | 52.66 | 39.1 | PARTIALLY SUPPORTED (Dice 0.6897 between 0.5 and 0.8) |
| whole_tumor | 0.914 | 0.841 | 0.956 | 0.875 | 4.2 | 178.75 | 163.51 | 9.3 | SUPPORTED (Dice 0.9137 >= 0.8) |
| tumor_core | 0.699 | 0.537 | 0.622 | 0.797 | 7.3 | 73.24 | 93.86 | -22.0 | PARTIALLY SUPPORTED (Dice 0.699 between 0.5 and 0.8) |

Lesion descriptors: `{"n_connected_components": 1, "largest_component_share": 1.0, "centroid_voxel": [57.7, 70.0, 33.2], "approx_laterality": "right (approximate: relative to the cropped brain volume and the image orientation metadata)"}`

Model probability confidence: `{"available": true, "non_enhancing_core": null, "edema": {"mean_probability": 0.7051, "fraction_below_0.6": 0.3066}, "enhancing_tumor": {"mean_probability": 0.7129, "fraction_below_0.6": 0.3063}}`

## 4. Guideline conformance: model output vs standard findings
_Each row is a finding the guidelines state (sentence retrieved verbatim). Code measures it on this patient's MRI and the model's mask. The ground-truth column shows whether the expert mask passes the same test. No LLM judges this section._

| Region | Standard finding | What the guideline says | Model | Ground truth | Needs | Result | Expert mask passes? |
|---|---|---|---|---|---|---|---|
| Edema | Edema region is brighter than normal brain on T2-FLAIR | "The “T2-FLAIR” mismatch sign occurs in well-circumscribed tumors that show homoge- neous hyperintensity on T2-weighted images with central signal drop-out and a thin rim of residual hyperintensity on T2-weighted fluid-attenuated in- version recovery (FLAIR) images." (johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt, p.8) | 1.942 | 1.617 | difference >= 0.5 SD | CONSISTENT | yes |
| Enhancing tumor | Enhancing tumor is brighter than normal brain on contrast T1 | "(C) T1-weighted gadolinium-enhanced sagittal MRI scan demonstrates further the extent of complex heterogenous tumor." (johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt, p.10) | 0.977 | 1.053 | difference >= 0.5 SD | CONSISTENT | yes |
| Non-enhancing core | Necrotic or non-enhancing core is darker on contrast T1 than enhancing tumor | "The imaging appearance of diffuse midline glioma, H3 K27-altered, is widely variable, ranging from nonenhancing and infiltrative to enhancing and necrotic tumors (28,29), as shown in Figures 5 and 6." (johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt, p.9) | n/a | 0.734 | difference >= 0.5 SD | NOT TESTABLE (core or enhancing tumor absent (or tiny)) | yes |
| Edema | Edema lies around the tumor core | "A,A na x i a lT 2 - w e i g h t e d scan shows a large, left parieto-occipital mass with little surrounding edema.B, The mass exhibits hemorrhage on susceptibility-weighted imaging and no enhancement following contrast adminis- tration (C)." (zj4928 (1).txt, p.9) | 0.727 | 0.492 | >= 50% of core within 3 voxels of edema | CONSISTENT | no |

## 5. Claim-by-claim validation
| # | Topic | Evidence | Claim | Cited | LLM verdict | Final verdict | Verification |
|---|---|---|---|---|---|---|---|
| 1 | region_enhancing_tumor | metrics | The model predicted an enhancing tumor region. | - | PARTIALLY SUPPORTED | PARTIALLY SUPPORTED | not machine-verified (see code-computed tables) |
| 2 | region_enhancing_tumor | guideline | The enhancing tumor region predicted by the model is brighter than normal brain on contrast T1. | [DOC 4] | INSUFFICIENT EVIDENCE | INSUFFICIENT EVIDENCE | invalid verdict replaced; quote verified in cited excerpt |
| 3 | region_edema | metrics | The model predicted a peritumoral edema region. | - | PARTIALLY SUPPORTED | PARTIALLY SUPPORTED | not machine-verified (see code-computed tables) |
| 4 | region_edema | guideline | The edema region predicted by the model is brighter than normal brain on T2-FLAIR. | [DOC 2] | INSUFFICIENT EVIDENCE | INSUFFICIENT EVIDENCE | invalid verdict replaced; quote verified in cited excerpt |
| 5 | region_edema | guideline | The edema region predicted by the model lies around the tumor core. | - | INSUFFICIENT EVIDENCE | INSUFFICIENT EVIDENCE | invalid verdict replaced; no valid [DOC n] cited |
| 6 | region_non_enhancing_core | metrics | The model did not predict a non-enhancing tumor core. | - | NOT SUPPORTED | NOT SUPPORTED | not machine-verified (see code-computed tables) |
| 7 | region_non_enhancing_core | guideline | The absence of a non-enhancing core prediction makes it untestable whether it is darker on contrast T1 than enhancing tumor. | [DOC 9] | INSUFFICIENT EVIDENCE | INSUFFICIENT EVIDENCE | invalid verdict replaced; quote verified in cited excerpt |
| 8 | segmentation_limitations | guideline | Automated segmentation models may produce false-positive and false-negative findings. | [DOC 5] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 9 | segmentation_limitations | guideline | Automated segmentation should be integrated with other information and not replace existing classification schemes. | [DOC 6] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 10 | clinical_correlation | guideline | Pathologic analysis remains the standard of care for brain tumor diagnosis. | [DOC 7] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |

### Guideline coverage per topic
| Topic | Guideline coverage |
|---|---|
| region_edema | [DOC 1], [DOC 2] |
| region_non_enhancing_core | [DOC 3], [DOC 1] |
| region_enhancing_tumor | [DOC 4], [DOC 1] |
| segmentation_limitations | [DOC 5], [DOC 6] |
| clinical_correlation | [DOC 7], [DOC 8] |
| case_pattern | [DOC 9], [DOC 1] |

## 6. Visual observations
The T1C and T2F multiplane overlays show the model's prediction (top row) and ground truth (bottom row). In all displayed slices, the model predicted peritumoral edema (green) and enhancing tumor (yellow). However, the model consistently missed the non-enhancing core (red) which is clearly visible in the ground truth across all axial, coronal, and sagittal views. For example, in axial (max tumor) #32, the ground truth shows 671 pixels of non-enhancing core, while the prediction shows 0. The predicted edema and enhancing tumor regions generally align with the ground truth, but the predicted edema appears larger than the ground truth in several slices (e.g., axial #32: 1014 predicted vs 420 ground truth edema pixels). The predicted enhancing tumor also appears larger than ground truth in some slices (e.g., axial #24: 836 predicted vs 376 ground truth enhancing tumor pixels).

## 7. Discrepancies and limitations
A major discrepancy is the complete absence of the non-enhancing tumor core in the model's prediction, despite its presence in the ground truth (Dice 0.0). The model predicted an enhancing tumor without a non-enhancing/necrotic core, which is an automatic consistency flag. For both edema and enhancing tumor, over 30% of predicted voxels had a probability below 0.6, indicating lower confidence in these regions. The mean confidence score alone does not establish segmentation accuracy. The output is not a clinical diagnosis and requires confirmation of the class mapping from the training code. The evaluation geometry involves approximate voxel spacing due to resizing.

## 8. Overall conclusion (not a diagnosis)
The model successfully segmented peritumoral edema and enhancing tumor, with Dice scores indicating partial support for these regions. Guideline conformance checks for these regions were consistent. However, the model completely failed to identify the non-enhancing tumor core, which was present in the ground truth, leading to a 'NOT SUPPORTED' verdict for this region. This significant omission, along with lower confidence in a substantial fraction of predicted edema and enhancing tumor voxels, highlights the limitations of automated segmentation. A radiologist's review is essential to validate these findings, especially concerning the missed non-enhancing core, and to correlate them with clinical information for accurate diagnosis and management, as automated methods should not replace expert clinical judgment.

## 9. Automatic verification warnings
- Numbers in the LLM text not found in the evidence: 0.727, 0.977, 1.942
- Self-audit flagged 1 statement(s); see Appendix D.

## Appendix A: Guideline excerpts used
- [DOC 1] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.9 (dense 0.527, tfidf 0.072)
- [DOC 2] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.8 (dense 0.539, tfidf 0.117)
- [DOC 3] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.7 (dense 0.538, tfidf 0.058)
- [DOC 4] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.10 (dense 0.611, tfidf 0.188)
- [DOC 5] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.5 (dense 0.388, tfidf 0.056)
- [DOC 6] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.5 (dense 0.38, tfidf 0.064)
- [DOC 7] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.12 (dense 0.566, tfidf 0.047)
- [DOC 8] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.7 (dense 0.51, tfidf 0.041)
- [DOC 9] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.9 (dense 0.43, tfidf 0.078)

### Retrieved guideline figures (cross-modal search)
- [FIG 1] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).pdf p.6 (score 0.813, via overlay image)
- [FIG 2] zj4928 (1).pdf p.3 (score 0.808, via overlay image)
- [FIG 3] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).pdf p.10 (score 0.335, via text query: case_pattern)
- [FIG 4] zj4928 (1).pdf p.9 (score 0.334, via text query: region_enhancing_tumor)
- [FIG 5] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).pdf p.7 (score 0.334, via text query: region_enhancing_tumor)
- [FIG 6] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).pdf p.9 (score 0.329, via text query: region_edema)

## Appendix B: Overlay images
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00010-000\overlays_v2\t1c_multiplane_overlay.png
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00010-000\overlays_v2\t2f_multiplane_overlay.png

## Appendix C: Slice facts
```json
[
  {
    "panel": "axial (max tumor) #32",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 1014,
      "enhancing_tumor": 542
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 671,
      "edema": 420,
      "enhancing_tumor": 402
    }
  },
  {
    "panel": "coronal (max tumor) #75",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 580,
      "enhancing_tumor": 362
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 260,
      "edema": 333,
      "enhancing_tumor": 283
    }
  },
  {
    "panel": "sagittal (max tumor) #59",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 744,
      "enhancing_tumor": 359
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 427,
      "edema": 356,
      "enhancing_tumor": 270
    }
  },
  {
    "panel": "axial 25% of extent #24",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 153,
      "enhancing_tumor": 836
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 188,
      "edema": 180,
      "enhancing_tumor": 376
    }
  },
  {
    "panel": "axial 75% of extent #40",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 968,
      "enhancing_tumor": 256
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 108,
      "edema": 868,
      "enhancing_tumor": 233
    }
  }
]
```

## Appendix D: Self-audit (LLM, text evidence only)
```json
{
  "unsupported_statements": [
    {
      "statement": "A radiologist's review is essential to validate these findings, especially concerning the missed non-enhancing core, and to correlate them with clinical information for accurate diagnosis and management, as automated methods should not replace expert clinical judgment.",
      "reason": "This statement reads as treatment advice and a diagnostic recommendation for the specific case, which goes beyond reporting facts from the evidence. While the evidence supports the general limitations of automated methods and the importance of clinical correlation and pathology, this phrasing constitutes direct advice for this patient's management."
    }
  ],
  "summary": "All other statements in the report are supported by the provided evidence."
}
```
