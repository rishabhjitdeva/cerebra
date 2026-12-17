# Model-Derived Finding and Guideline-Based Validation

**Case:** BraTS-SSA-00007-000  |  **Generated:** 2026-10-31 20:02  |  **LLM:** gemini-2.5-flash

> **Research draft, not a clinical report.** The segmentation model outputs regions, not a diagnosis.
> Metrics, verdicts on ground-truth agreement and quote checks below are computed in code;
> narrative text is LLM-generated and must be reviewed by a qualified radiologist with clinical correlation.

## 1. Overall status (computed in code)
- Segmentation vs ground truth (whole tumor): **SUPPORTED** (Dice 0.8603 >= 0.8)
- Guideline claims verified: **4/5**
- Topics with no guideline coverage: none
- Rule-based flags: Enhancing tumor predicted without a non-enhancing/necrotic core.; Prediction is fragmented (6 connected components).; Ground truth contains non_enhancing_core but the model predicted none (missed).; Low agreement for non_enhancing_core (Dice 0.0).
- Input integrity: rag_features.json agrees with the prediction volume.

## 2. Model-derived finding
The automated segmentation model predicted regions of peritumoral edema and enhancing tumor for patient BraTS-SSA-00007-000. However, it did not predict any non-enhancing tumor core, which was present in the ground truth.

## 3. Quantitative validation
_Geometry: evaluation in model space (brain crop resized to 96x96x64); MRI and ground truth went through the same transforms, labels with nearest-neighbour; voxel size = original spacing x crop/resize factor, so mL and mm values are approximate._

| Region | Dice | IoU | Sens. | Prec. | HD95 mm | Pred mL | GT mL | Vol diff % | Code verdict |
|---|---|---|---|---|---|---|---|---|---|
| non_enhancing_core | 0.000 | 0.000 | 0.000 | n/a | n/a | 0.00 | 29.79 | -100.0 | NOT SUPPORTED (present in ground truth but not predicted (missed)) |
| edema | 0.808 | 0.677 | 0.767 | 0.853 | 13.7 | 164.92 | 183.23 | -10.0 | SUPPORTED (Dice 0.8077 >= 0.8) |
| enhancing_tumor | 0.831 | 0.711 | 0.837 | 0.826 | 3.6 | 82.89 | 81.82 | 1.3 | SUPPORTED (Dice 0.8314 >= 0.8) |
| whole_tumor | 0.860 | 0.755 | 0.792 | 0.942 | 14.3 | 247.81 | 294.85 | -16.0 | SUPPORTED (Dice 0.8603 >= 0.8) |
| tumor_core | 0.775 | 0.632 | 0.675 | 0.909 | 9.5 | 82.89 | 111.62 | -25.7 | PARTIALLY SUPPORTED (Dice 0.7748 between 0.5 and 0.8) |

Lesion descriptors: `{"n_connected_components": 6, "largest_component_share": 1.0, "centroid_voxel": [32.7, 62.9, 34.6], "approx_laterality": "left (approximate: relative to the cropped brain volume and the image orientation metadata)"}`

Model probability confidence: `{"available": true, "non_enhancing_core": null, "edema": {"mean_probability": 0.7531, "fraction_below_0.6": 0.2123}, "enhancing_tumor": {"mean_probability": 0.7073, "fraction_below_0.6": 0.2942}}`

## 4. Claim-by-claim validation
| # | Topic | Evidence | Claim | Cited | LLM verdict | Final verdict | Verification |
|---|---|---|---|---|---|---|---|
| 1 | region_edema | metrics | The model successfully segmented the peritumoral edema region. | - | SUPPORTED | SUPPORTED | not machine-verified (see code-computed tables) |
| 2 | region_edema | guideline | Peritumoral edema is a relevant imaging feature for tumor characterization in guidelines. | [DOC 1], [DOC 2] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 3 | region_enhancing_tumor | metrics | The model successfully segmented the enhancing tumor region. | - | SUPPORTED | SUPPORTED | not machine-verified (see code-computed tables) |
| 4 | region_enhancing_tumor | guideline | Tumor enhancement is a key feature discussed in guidelines for tumor classification. | [DOC 5], [DOC 3] | SUPPORTED | INSUFFICIENT EVIDENCE | quote NOT found in cited excerpt |
| 5 | region_non_enhancing_core | metrics | The model did not predict any non-enhancing tumor core. | - | NOT SUPPORTED | NOT SUPPORTED | not machine-verified (see code-computed tables) |
| 6 | region_non_enhancing_core | guideline | Non-enhancing lesions are a recognized characteristic in guidelines for tumor description. | [DOC 3], [DOC 4] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 7 | segmentation_limitations | guideline | Automated segmentation models have inherent limitations and can produce false findings. | [DOC 6], [DOC 7] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 8 | clinical_correlation | guideline | Pathologic analysis and clinical correlation remain the standard of care for brain tumor diagnosis. | [DOC 8], [DOC 2] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 9 | case_pattern | rule | The model predicted enhancing tumor without a non-enhancing/necrotic core. | - | SUPPORTED | SUPPORTED | not machine-verified (see code-computed tables) |

### Guideline coverage per topic
| Topic | Guideline coverage |
|---|---|
| region_edema | [DOC 1], [DOC 2] |
| region_non_enhancing_core | [DOC 3], [DOC 4] |
| region_enhancing_tumor | [DOC 5], [DOC 3] |
| segmentation_limitations | [DOC 6], [DOC 7] |
| clinical_correlation | [DOC 8], [DOC 2] |
| case_pattern | [DOC 3], [DOC 4] |

## 5. Visual observations
The MRI overlay images show the model's prediction (red=non-enhancing core, green=edema, yellow=enhancing tumor) compared to ground truth. Across all displayed axial, coronal, and sagittal slices, the model's segmentation for edema (green) and enhancing tumor (yellow) generally aligns with the ground truth. However, the model consistently failed to predict the non-enhancing tumor core (red), which is clearly visible in the ground truth across multiple slices, particularly in the axial (max tumor) #35 and coronal (max tumor) #64 panels. The ground truth shows a central non-enhancing core surrounded by enhancing tumor and edema, a pattern not fully replicated by the model.

## 6. Discrepancies and limitations
A significant discrepancy is the complete absence of predicted non-enhancing tumor core (label 1), despite its presence in the ground truth, leading to a Dice score of 0.0 for this region. This also resulted in the 'tumor core' region being only partially supported (Dice 0.7748). The prediction is fragmented into 6 connected components, and enhancing tumor was predicted without a non-enhancing/necrotic core. Limitations include that mean confidence does not establish segmentation accuracy, the class mapping must be confirmed from the training code, and this output is not a clinical diagnosis.

## 7. Overall conclusion (not a diagnosis)
The automated model demonstrated strong agreement with ground truth for peritumoral edema and enhancing tumor regions. However, its complete failure to segment the non-enhancing tumor core represents a critical limitation, leading to a fragmented prediction and only partial support for the overall tumor core. A radiologist's review is essential to confirm the presence and extent of all tumor components, especially the non-enhancing core, and to correlate these imaging findings with the patient's clinical context and other diagnostic information.

## 8. Automatic verification warnings
- At least one guideline quote could not be verified; those claims were downgraded.
- Self-audit flagged 5 statement(s); see Appendix D.

## Appendix A: Guideline excerpts used
- [DOC 1] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.8 (dense 0.539, tfidf 0.117)
- [DOC 2] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.7 (dense 0.53, tfidf 0.102)
- [DOC 3] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.9 (dense 0.507, tfidf 0.042)
- [DOC 4] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.8 (dense 0.531, tfidf 0.039)
- [DOC 5] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.10 (dense 0.611, tfidf 0.188)
- [DOC 6] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.5 (dense 0.388, tfidf 0.056)
- [DOC 7] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.5 (dense 0.38, tfidf 0.064)
- [DOC 8] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.12 (dense 0.566, tfidf 0.047)

## Appendix B: Overlay images
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00007-000\overlays_v2\t1c_multiplane_overlay.png
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00007-000\overlays_v2\t2f_multiplane_overlay.png

## Appendix C: Slice facts
```json
[
  {
    "panel": "axial (max tumor) #35",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 1226,
      "enhancing_tumor": 680
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 379,
      "edema": 1168,
      "enhancing_tumor": 627
    }
  },
  {
    "panel": "coronal (max tumor) #64",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 528,
      "enhancing_tumor": 472
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 345,
      "edema": 528,
      "enhancing_tumor": 489
    }
  },
  {
    "panel": "sagittal (max tumor) #29",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 933,
      "enhancing_tumor": 416
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 58,
      "edema": 1013,
      "enhancing_tumor": 394
    }
  },
  {
    "panel": "axial 25% of extent #26",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 910,
      "enhancing_tumor": 591
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 215,
      "edema": 973,
      "enhancing_tumor": 467
    }
  },
  {
    "panel": "axial 75% of extent #45",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 789,
      "enhancing_tumor": 65
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 0,
      "edema": 954,
      "enhancing_tumor": 194
    }
  }
]
```

## Appendix D: Self-audit (LLM, text evidence only)
```json
{
  "unsupported_statements": [
    {
      "statement": "The MRI overlay images show the model's prediction (red=non-enhancing core, green=edema, yellow=enhancing tumor) compared to ground truth.",
      "reason": "This statement describes visual content that is not provided in the textual evidence. The instruction is to judge only against text evidence."
    },
    {
      "statement": "Across all displayed axial, coronal, and sagittal slices, the model's segmentation for edema (green) and enhancing tumor (yellow) generally aligns with the ground truth.",
      "reason": "This statement is a judgment based on visual evidence not provided in the textual evidence."
    },
    {
      "statement": "which is clearly visible in the ground truth across multiple slices, particularly in the axial (max tumor) #35 and coronal (max tumor) #64 panels.",
      "reason": "This statement is a judgment based on visual evidence not provided in the textual evidence."
    },
    {
      "statement": "The ground truth shows a central non-enhancing core surrounded by enhancing tumor and edema, a pattern not fully replicated by the model.",
      "reason": "This statement describes a visual pattern and makes a judgment based on visual evidence not provided in the textual evidence."
    },
    {
      "statement": "A radiologist's review is essential to confirm the presence and extent of all tumor components, especially the non-enhancing core, and to correlate these imaging findings with the patient's clinical context and other diagnostic information.",
      "reason": "This statement reads as treatment advice or a recommendation for clinical action, which falls under the prohibited categories (diagnosis, grade, prognosis, or treatment advice)."
    }
  ],
  "summary": "The report contains several statements that describe visual content or make judgments based on visual evidence, which cannot be verified against the provided textual evidence. Additionally, one statement offers clinical advice, falling outside the scope of factual reporting. All other factual claims regarding model performance and guideline relevance are supported by the textual evidence."
}
```
