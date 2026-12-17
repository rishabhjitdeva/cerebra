# Model-Derived Finding and Guideline-Based Validation

**Case:** BraTS-SSA-00008-000  |  **Generated:** 2026-10-31 21:42  |  **LLM:** gemini-2.5-flash

> **Research draft, not a clinical report.** The segmentation model outputs regions, not a diagnosis.
> Metrics, verdicts on ground-truth agreement and quote checks below are computed in code;
> narrative text is LLM-generated and must be reviewed by a qualified radiologist with clinical correlation.

## 1. Overall status (computed in code)
- Segmentation vs ground truth (whole tumor): **SUPPORTED** (Dice 0.8785 >= 0.8)
- Guideline claims verified: **4/5**
- Topics with no guideline coverage: none
- Rule-based flags: Enhancing tumor predicted without a non-enhancing/necrotic core.; Ground truth contains non_enhancing_core but the model predicted none (missed).; Low agreement for non_enhancing_core (Dice 0.0).
- Input integrity: rag_features.json agrees with the prediction volume.

## 2. Model-derived finding
The automated segmentation model predicted regions identified as peritumoral edema (label 2) and enhancing tumor (label 3). It did not predict any non-enhancing tumor core (label 1). The predicted lesion is approximately left-sided within the cropped brain volume.

## 3. Quantitative validation
_Geometry: evaluation in model space (brain crop resized to 96x96x64); MRI and ground truth went through the same transforms, labels with nearest-neighbour; voxel size = original spacing x crop/resize factor, so mL and mm values are approximate._

| Region | Dice | IoU | Sens. | Prec. | HD95 mm | Pred mL | GT mL | Vol diff % | Code verdict |
|---|---|---|---|---|---|---|---|---|---|
| non_enhancing_core | 0.000 | 0.000 | 0.000 | n/a | n/a | 0.00 | 19.67 | -100.0 | NOT SUPPORTED (present in ground truth but not predicted (missed)) |
| edema | 0.598 | 0.427 | 0.665 | 0.543 | 6.2 | 58.67 | 47.92 | 22.4 | PARTIALLY SUPPORTED (Dice 0.5982 between 0.5 and 0.8) |
| enhancing_tumor | 0.598 | 0.426 | 0.949 | 0.436 | 7.0 | 55.80 | 25.64 | 117.6 | PARTIALLY SUPPORTED (Dice 0.5978 between 0.5 and 0.8) |
| whole_tumor | 0.878 | 0.783 | 0.979 | 0.797 | 4.4 | 114.47 | 93.23 | 22.8 | SUPPORTED (Dice 0.8785 >= 0.8) |
| tumor_core | 0.737 | 0.583 | 0.822 | 0.668 | 8.9 | 55.80 | 45.31 | 23.1 | PARTIALLY SUPPORTED (Dice 0.7368 between 0.5 and 0.8) |

Lesion descriptors: `{"n_connected_components": 1, "largest_component_share": 1.0, "centroid_voxel": [31.2, 37.0, 37.4], "approx_laterality": "left (approximate: relative to the cropped brain volume and the image orientation metadata)"}`

Model probability confidence: `{"available": true, "non_enhancing_core": null, "edema": {"mean_probability": 0.7346, "fraction_below_0.6": 0.2761}, "enhancing_tumor": {"mean_probability": 0.7678, "fraction_below_0.6": 0.2134}}`

## 4. Claim-by-claim validation
| # | Topic | Evidence | Claim | Cited | LLM verdict | Final verdict | Verification |
|---|---|---|---|---|---|---|---|
| 1 | region_edema | metrics | The model predicted a region identified as peritumoral edema, showing partial agreement with the ground truth. | - | PARTIALLY SUPPORTED | PARTIALLY SUPPORTED | not machine-verified (see code-computed tables) |
| 2 | region_edema | guideline | Peritumoral edema is an imaging feature that can be demonstrated on T2-weighted fluid-attenuated inversion recovery (FLAIR) images. | [DOC 2] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 3 | region_non_enhancing_core | metrics | The model did not predict any non-enhancing tumor core, despite its presence in the ground truth. | - | NOT SUPPORTED | NOT SUPPORTED | not machine-verified (see code-computed tables) |
| 4 | region_non_enhancing_core | guideline | Non-enhancing lesions can be observed in certain tumor types on T2-weighted FLAIR MRI. | [DOC 4] | SUPPORTED | INSUFFICIENT EVIDENCE | quote NOT found in cited excerpt |
| 5 | region_enhancing_tumor | metrics | The model predicted a region identified as enhancing tumor, showing partial agreement with the ground truth. | - | PARTIALLY SUPPORTED | PARTIALLY SUPPORTED | not machine-verified (see code-computed tables) |
| 6 | region_enhancing_tumor | guideline | Contrast enhancement is a common imaging feature in certain tumors, often demonstrated on T1-weighted gadolinium-enhanced MRI. | [DOC 3] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 7 | segmentation_limitations | guideline | Automated segmentation models, like other machine learning algorithms, may provide misleading or noncontributory profiles in some clinical scenarios. | [DOC 7] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 8 | clinical_correlation | guideline | Pathologic analysis will remain the standard of care in brain tumor diagnosis, and imaging findings should be integrated with histologic and other molecular information. | [DOC 8] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 9 | case_pattern | rule | The model predicted enhancing tumor and edema but completely missed the non-enhancing core, which was present in the ground truth. | - | NOT SUPPORTED | NOT SUPPORTED | not machine-verified (see code-computed tables) |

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
The MRI overlay images for T1C and T2F modalities show the model's prediction (top row) and ground truth (bottom row) across multiple planes. The model's prediction consistently displays green (edema) and yellow (enhancing tumor) regions. In contrast, the ground truth images consistently show a central red region (non-enhancing core) surrounded by yellow (enhancing tumor) and green (edema). The model's predicted enhancing tumor (yellow) and edema (green) regions appear to cover areas where the ground truth indicates non-enhancing core (red), enhancing tumor (yellow), and edema (green). For example, in axial slice #37, the prediction shows 583 pixels of enhancing tumor and 378 pixels of edema, while the ground truth shows 175 pixels of non-enhancing core, 276 pixels of enhancing tumor, and 351 pixels of edema. This indicates the model overestimates enhancing tumor and edema volumes and completely misses the non-enhancing core.

## 6. Discrepancies and limitations
A significant discrepancy is the complete absence of the non-enhancing tumor core in the model's prediction, despite its presence in the ground truth (Dice 0.0). The model predicted enhancing tumor without a non-enhancing core, which is flagged as an automatic consistency check. While the whole tumor Dice score is supported (0.8785), the individual Dice scores for edema (0.5982) and enhancing tumor (0.5978) indicate only partial agreement. The model also overestimates the volumes of enhancing tumor and edema compared to the ground truth. General limitations include that mean confidence does not establish segmentation accuracy, the class mapping must be confirmed from the training code, and the output is not a clinical diagnosis.

## 7. Overall conclusion (not a diagnosis)
The automated segmentation model partially supports the presence of peritumoral edema and enhancing tumor, with Dice scores around 0.6. However, it completely failed to identify the non-enhancing tumor core, which was present in the ground truth. The visual overlays confirm this significant disagreement, showing the model's predicted enhancing tumor and edema in regions where the ground truth indicates a non-enhancing core. This highlights the critical need for a radiologist to review automated segmentation outputs, integrate them with histologic and other molecular information, and perform clinical correlation, as automated outputs are not clinical diagnoses.

## 8. Automatic verification warnings
- At least one guideline quote could not be verified; those claims were downgraded.
- Self-audit flagged 4 statement(s); see Appendix D.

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
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00008-000\overlays_v2\t1c_multiplane_overlay.png
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00008-000\overlays_v2\t2f_multiplane_overlay.png

## Appendix C: Slice facts
```json
[
  {
    "panel": "axial (max tumor) #37",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 378,
      "enhancing_tumor": 583
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 175,
      "edema": 351,
      "enhancing_tumor": 276
    }
  },
  {
    "panel": "coronal (max tumor) #36",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 339,
      "enhancing_tumor": 436
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 226,
      "edema": 276,
      "enhancing_tumor": 178
    }
  },
  {
    "panel": "sagittal (max tumor) #32",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 251,
      "enhancing_tumor": 367
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 226,
      "edema": 181,
      "enhancing_tumor": 180
    }
  },
  {
    "panel": "axial 25% of extent #31",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 269,
      "enhancing_tumor": 522
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 102,
      "edema": 259,
      "enhancing_tumor": 269
    }
  },
  {
    "panel": "axial 75% of extent #46",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 422,
      "enhancing_tumor": 117
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 123,
      "edema": 214,
      "enhancing_tumor": 82
    }
  }
]
```

## Appendix D: Self-audit (LLM, text evidence only)
```json
{
  "unsupported_statements": [
    {
      "statement": "Peritumoral edema is an imaging feature that can be demonstrated on T2-weighted fluid-attenuated inversion recovery (FLAIR) images.",
      "reason": "The provided supporting quote from DOC 2 discusses the T2-FLAIR mismatch sign but does not explicitly state that peritumoral edema itself is an imaging feature demonstrated on T2-FLAIR images. The statement is a general medical fact not directly supported by the specific excerpt."
    },
    {
      "statement": "Automated segmentation models, like other machine learning algorithms, may provide misleading or noncontributory profiles in some clinical scenarios.",
      "reason": "The supporting quote from DOC 7 refers specifically to limitations of 'methylation profiling,' not 'automated segmentation models' or 'other machine learning algorithms.' The claim makes an unsupported generalization."
    },
    {
      "statement": "imaging findings should be integrated with histologic and other molecular information.",
      "reason": "This part of the claim is not explicitly supported by the cited DOC 8. While DOC 8 emphasizes the primacy of pathologic analysis, it does not state that 'imaging findings' should be integrated with histologic and other molecular information. DOC 7 mentions integrating 'methylation profiling' but this is a different context and not cited for this claim."
    },
    {
      "statement": "This highlights the critical need for a radiologist to review automated segmentation outputs, integrate them with histologic and other molecular information, and perform clinical correlation, as automated outputs are not clinical diagnoses.",
      "reason": "This statement contains clinical advice/recommendations ('critical need for a radiologist to review,' 'integrate them,' 'perform clinical correlation') and generalizes the integration of 'methylation profiling' (from DOC 7) to 'automated segmentation outputs.' While the evidence states that the output is not a clinical diagnosis, it does not prescribe these specific clinical actions or integration methods."
    }
  ],
  "summary": "The report contains several statements that are either not directly supported by the provided evidence or read as clinical advice/recommendations. Specifically, generalizations about imaging features and limitations of machine learning models are made without direct textual support. Additionally, the overall conclusion includes prescriptive clinical actions (e.g., need for radiologist review, integration with other information, clinical correlation) which fall outside the scope of factual reporting based on the given evidence."
}
```
