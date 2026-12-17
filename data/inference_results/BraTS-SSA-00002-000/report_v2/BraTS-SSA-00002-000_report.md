# Model-Derived Finding and Guideline-Based Validation

**Case:** BraTS-SSA-00002-000  |  **Generated:** 2026-10-16 14:18  |  **LLM:** gemini-2.5-flash

> **Research draft, not a clinical report.** The segmentation model outputs regions, not a diagnosis.
> Metrics, verdicts on ground-truth agreement and quote checks below are computed in code;
> narrative text is LLM-generated and must be reviewed by a qualified radiologist with clinical correlation.

## 1. Overall status (computed in code)
- Segmentation vs ground truth (whole tumor): **SUPPORTED** (Dice 0.8903 >= 0.8)
- Guideline claims verified: **5/5**
- Topics with no guideline coverage: none
- Rule-based flags: Enhancing tumor predicted without a non-enhancing/necrotic core.; Ground truth contains non_enhancing_core but the model predicted none (missed).; Low agreement for non_enhancing_core (Dice 0.0).; edema: over 30% of predicted voxels have probability below 0.6.; enhancing_tumor: over 30% of predicted voxels have probability below 0.6.
- Input integrity: rag_features.json agrees with the prediction volume.

## 2. Model-derived finding
The automated model segmented peritumoral edema and enhancing tumor regions. It did not predict any non-enhancing tumor core, despite its presence in the ground truth.

## 3. Quantitative validation
_Geometry: evaluation in model space (brain crop resized to 96x96x64); MRI and ground truth went through the same transforms, labels with nearest-neighbour; voxel size = original spacing x crop/resize factor, so mL and mm values are approximate._

| Region | Dice | IoU | Sens. | Prec. | HD95 mm | Pred mL | GT mL | Vol diff % | Code verdict |
|---|---|---|---|---|---|---|---|---|---|
| non_enhancing_core | 0.000 | 0.000 | 0.000 | n/a | n/a | 0.00 | 6.61 | -100.0 | NOT SUPPORTED (present in ground truth but not predicted (missed)) |
| edema | 0.884 | 0.792 | 0.856 | 0.913 | 4.4 | 178.81 | 190.77 | -6.3 | SUPPORTED (Dice 0.8838 >= 0.8) |
| enhancing_tumor | 0.638 | 0.468 | 0.752 | 0.554 | 27.4 | 29.12 | 21.46 | 35.7 | PARTIALLY SUPPORTED (Dice 0.6378 between 0.5 and 0.8) |
| whole_tumor | 0.890 | 0.802 | 0.868 | 0.914 | 4.7 | 207.93 | 218.84 | -5.0 | SUPPORTED (Dice 0.8903 >= 0.8) |
| tumor_core | 0.701 | 0.540 | 0.714 | 0.689 | 28.4 | 29.12 | 28.08 | 3.7 | PARTIALLY SUPPORTED (Dice 0.7011 between 0.5 and 0.8) |

Lesion descriptors: `{"n_connected_components": 2, "largest_component_share": 0.878, "centroid_voxel": [60.2, 46.5, 41.4], "approx_laterality": "right (approximate: relative to the cropped brain volume and the image orientation metadata)"}`

Model probability confidence: `{"available": true, "non_enhancing_core": null, "edema": {"mean_probability": 0.7159, "fraction_below_0.6": 0.3152}, "enhancing_tumor": {"mean_probability": 0.6963, "fraction_below_0.6": 0.378}}`

## 4. Claim-by-claim validation
| # | Topic | Evidence | Claim | Cited | LLM verdict | Final verdict | Verification |
|---|---|---|---|---|---|---|---|
| 1 | region_edema | metrics | The model predicted peritumoral edema with high agreement to ground truth. | - | SUPPORTED | SUPPORTED | not machine-verified (see code-computed tables) |
| 2 | region_edema | guideline | Peritumoral edema is a recognized region in brain tumor imaging, often assessed with T2-FLAIR sequences. | [DOC 1] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 3 | region_non_enhancing_core | metrics | The model did not predict non-enhancing tumor core, which was present in the ground truth. | - | NOT SUPPORTED | NOT SUPPORTED | not machine-verified (see code-computed tables) |
| 4 | region_non_enhancing_core | guideline | Non-enhancing tumor components are recognized features in brain tumor imaging. | [DOC 4] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 5 | region_enhancing_tumor | metrics | The model predicted enhancing tumor with partial agreement to ground truth. | - | PARTIALLY SUPPORTED | PARTIALLY SUPPORTED | not machine-verified (see code-computed tables) |
| 6 | region_enhancing_tumor | guideline | Enhancing tumor is a recognized feature in brain tumor imaging, typically seen on gadolinium-enhanced T1-weighted MRI. | [DOC 3] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 7 | segmentation_limitations | guideline | Automated segmentation, like other machine learning applications in medicine, has inherent limitations. | [DOC 7] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 8 | clinical_correlation | guideline | Radiologist review and clinical correlation are essential, as pathologic analysis remains the standard of care for brain tumor diagnosis. | [DOC 8] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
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
The MRI overlay images show the model's prediction (top row) and ground truth (bottom row) across multiple planes. The model consistently predicted peritumoral edema (green) and enhancing tumor (yellow). However, the non-enhancing core (red), which is visible in the ground truth in coronal, sagittal, and axial 25% extent slices, was entirely missed by the model. For edema, the prediction generally aligns well with ground truth, particularly in axial (max tumor) #43. For enhancing tumor, there are visible discrepancies in extent and location compared to ground truth, such as in coronal (max tumor) #37 where the model's yellow region is smaller than ground truth, and in axial 75% of extent #48 where the model overestimates enhancing tumor.

## 6. Discrepancies and limitations
The most significant discrepancy is the complete failure to predict the non-enhancing tumor core (Dice 0.0), which was present in the ground truth. This resulted in the model predicting enhancing tumor without a non-enhancing/necrotic core. The enhancing tumor prediction achieved only partial support (Dice 0.6378) and showed a volume difference of +35.7% compared to ground truth. Furthermore, over 30% of predicted voxels for both edema and enhancing tumor had confidence probabilities below 0.6, indicating lower model certainty in these regions. General limitations include that mean confidence does not establish segmentation accuracy, and the output is not a clinical diagnosis.

## 7. Overall conclusion (not a diagnosis)
The model demonstrated strong performance in segmenting peritumoral edema, with high quantitative agreement and visual consistency. However, its performance for enhancing tumor was only partially supported, and it completely missed the non-enhancing tumor core, which was present in the ground truth. This critical omission, along with lower confidence in a significant portion of predicted voxels, highlights the limitations of automated segmentation. A radiologist must thoroughly review these findings, correlate them with the patient's clinical history, and consider additional imaging characteristics, as automated outputs are not a substitute for clinical diagnosis.

## 8. Automatic verification warnings
- Self-audit flagged 2 statement(s); see Appendix D.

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
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00002-000\overlays_v2\t1c_multiplane_overlay.png
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00002-000\overlays_v2\t2f_multiplane_overlay.png

## Appendix C: Slice facts
```json
[
  {
    "panel": "axial (max tumor) #43",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 1651,
      "enhancing_tumor": 0
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 0,
      "edema": 1544,
      "enhancing_tumor": 0
    }
  },
  {
    "panel": "coronal (max tumor) #37",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 713,
      "enhancing_tumor": 184
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 140,
      "edema": 821,
      "enhancing_tumor": 135
    }
  },
  {
    "panel": "sagittal (max tumor) #58",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 1460,
      "enhancing_tumor": 197
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 15,
      "edema": 1603,
      "enhancing_tumor": 132
    }
  },
  {
    "panel": "axial 25% of extent #18",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 178,
      "enhancing_tumor": 38
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 121,
      "edema": 308,
      "enhancing_tumor": 106
    }
  },
  {
    "panel": "axial 75% of extent #48",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 1409,
      "enhancing_tumor": 125
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 0,
      "edema": 1418,
      "enhancing_tumor": 30
    }
  }
]
```

## Appendix D: Self-audit (LLM, text evidence only)
```json
{
  "unsupported_statements": [
    {
      "statement": "such as in coronal (max tumor) #37 where the model's yellow region is smaller than ground truth",
      "reason": "Evidence 3 for 'coronal (max tumor) #37' shows prediction_pixels.enhancing_tumor as 184 and ground_truth_pixels.enhancing_tumor as 135, indicating the model's predicted region was larger, not smaller, than the ground truth."
    },
    {
      "statement": "A radiologist must thoroughly review these findings, correlate them with the patient's clinical history, and consider additional imaging characteristics, as automated outputs are not a substitute for clinical diagnosis.",
      "reason": "This statement reads as direct advice or instruction regarding clinical workflow and diagnosis, which falls under the category of diagnosis, prognosis, or treatment advice."
    }
  ],
  "summary": "Two statements in the report were identified as either not supported by the evidence or reading as a diagnosis/treatment advice. One statement in the 'visual_observations' section incorrectly described the relative size of the predicted enhancing tumor compared to ground truth for a specific slice. Another statement in the 'overall_conclusion' section provided direct advice on clinical workflow and diagnosis, which is outside the scope of factual reporting."
}
```
