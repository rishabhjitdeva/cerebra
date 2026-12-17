# Model-Derived Finding and Guideline-Based Validation

**Case:** BraTS-SSA-00009-000  |  **Generated:** 2026-11-01 11:11  |  **LLM:** gemini-2.5-flash

> **Research draft, not a clinical report.** The segmentation model outputs regions, not a diagnosis.
> Metrics, verdicts on ground-truth agreement and quote checks below are computed in code;
> narrative text is LLM-generated and must be reviewed by a qualified radiologist with clinical correlation.

## 1. Overall status (computed in code)
- Segmentation vs ground truth (whole tumor): **PARTIALLY SUPPORTED** (Dice 0.7335 between 0.5 and 0.8)
- Guideline conformance (model output vs standard findings): **2/3 consistent**
- Guideline claims verified: **4/7**
- Topics with no guideline coverage: none
- Rule-based flags: Enhancing tumor predicted without a non-enhancing/necrotic core.; Ground truth contains non_enhancing_core but the model predicted none (missed).; Low agreement for non_enhancing_core (Dice 0.0).; Model predicted edema but ground truth contains none (possible false positive).; Low agreement for edema (Dice 0.0).
- Input integrity: rag_features.json agrees with the prediction volume.

## 2. Model-derived finding
The automated segmentation model predicted regions corresponding to peritumoral edema and enhancing tumor for patient BraTS-SSA-00009-000, totaling 5817 voxels. The model did not predict any non-enhancing tumor core. The predicted lesion is near the midline and consists of two connected components, with the largest component comprising 79.9% of the total predicted tumor volume.

## 3. Quantitative validation
_Geometry: evaluation in model space (brain crop resized to 96x96x64); MRI and ground truth went through the same transforms, labels with nearest-neighbour; voxel size = original spacing x crop/resize factor, so mL and mm values are approximate._

| Region | Dice | IoU | Sens. | Prec. | HD95 mm | Pred mL | GT mL | Vol diff % | Code verdict |
|---|---|---|---|---|---|---|---|---|---|
| non_enhancing_core | 0.000 | 0.000 | 0.000 | n/a | n/a | 0.00 | 0.83 | -100.0 | NOT SUPPORTED (present in ground truth but not predicted (missed)) |
| edema | 0.000 | 0.000 | n/a | 0.000 | n/a | 8.07 | 0.00 | n/a | NOT SUPPORTED (predicted but absent in ground truth (false positive)) |
| enhancing_tumor | 0.832 | 0.712 | 0.985 | 0.720 | 8.1 | 28.17 | 20.58 | 36.9 | SUPPORTED (Dice 0.8316 >= 0.8) |
| whole_tumor | 0.734 | 0.579 | 0.988 | 0.584 | 64.4 | 36.23 | 21.41 | 69.2 | PARTIALLY SUPPORTED (Dice 0.7335 between 0.5 and 0.8) |
| tumor_core | 0.851 | 0.741 | 0.986 | 0.749 | 4.3 | 28.17 | 21.41 | 31.6 | SUPPORTED (Dice 0.8511 >= 0.8) |

Lesion descriptors: `{"n_connected_components": 2, "largest_component_share": 0.799, "centroid_voxel": [48.7, 36.7, 18.7], "approx_laterality": "near midline (approximate: relative to the cropped brain volume and the image orientation metadata)"}`

Model probability confidence: `{"available": true, "non_enhancing_core": null, "edema": {"mean_probability": 0.6925, "fraction_below_0.6": 0.2826}, "enhancing_tumor": {"mean_probability": 0.8947, "fraction_below_0.6": 0.1017}}`

## 4. Guideline conformance: model output vs standard findings
_Each row is a finding the guidelines state (sentence retrieved verbatim). Code measures it on this patient's MRI and the model's mask. The ground-truth column shows whether the expert mask passes the same test. No LLM judges this section._

| Region | Standard finding | What the guideline says | Model | Ground truth | Needs | Result | Expert mask passes? |
|---|---|---|---|---|---|---|---|
| Edema | Edema region is brighter than normal brain on T2-FLAIR | "The “T2-FLAIR” mismatch sign occurs in well-circumscribed tumors that show homoge- neous hyperintensity on T2-weighted images with central signal drop-out and a thin rim of residual hyperintensity on T2-weighted fluid-attenuated in- version recovery (FLAIR) images." (johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt, p.8) | 0.909 | n/a | difference >= 0.5 SD | CONSISTENT | n/a |
| Enhancing tumor | Enhancing tumor is brighter than normal brain on contrast T1 | "(C) T1-weighted gadolinium-enhanced sagittal MRI scan demonstrates further the extent of complex heterogenous tumor." (johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt, p.10) | 1.247 | 1.453 | difference >= 0.5 SD | CONSISTENT | yes |
| Non-enhancing core | Necrotic or non-enhancing core is darker on contrast T1 than enhancing tumor | "The imaging appearance of diffuse midline glioma, H3 K27-altered, is widely variable, ranging from nonenhancing and infiltrative to enhancing and necrotic tumors (28,29), as shown in Figures 5 and 6." (johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt, p.9) | n/a | -0.422 | difference >= 0.5 SD | NOT TESTABLE (core or enhancing tumor absent (or tiny)) | no |
| Edema | Edema lies around the tumor core | "A,A na x i a lT 2 - w e i g h t e d scan shows a large, left parieto-occipital mass with little surrounding edema.B, The mass exhibits hemorrhage on susceptibility-weighted imaging and no enhancement following contrast adminis- tration (C)." (zj4928 (1).txt, p.9) | 0.157 | n/a | >= 50% of core within 3 voxels of edema | INCONSISTENT | n/a |

## 5. Claim-by-claim validation
| # | Topic | Evidence | Claim | Cited | LLM verdict | Final verdict | Verification |
|---|---|---|---|---|---|---|---|
| 1 | region_enhancing_tumor | metrics | The model predicted an enhancing tumor region with a Dice score of 0.8316, which is considered supported. | - | SUPPORTED | SUPPORTED | not machine-verified (see code-computed tables) |
| 2 | region_enhancing_tumor | guideline | The model's enhancing tumor region is brighter than normal brain on contrast T1, consistent with guideline criteria. | [DOC 5] | INSUFFICIENT EVIDENCE | INSUFFICIENT EVIDENCE | invalid verdict replaced; quote verified in cited excerpt |
| 3 | region_enhancing_tumor | guideline | Enhancing tumor is a recognized imaging feature discussed in guidelines. | [DOC 5] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 4 | region_edema | metrics | The model predicted peritumoral edema, but it was absent in the ground truth, resulting in a Dice score of 0.0. | - | NOT SUPPORTED | NOT SUPPORTED | not machine-verified (see code-computed tables) |
| 5 | region_edema | guideline | The model's edema region is brighter than normal brain on T2-FLAIR, consistent with guideline criteria. | [DOC 1] | INSUFFICIENT EVIDENCE | INSUFFICIENT EVIDENCE | invalid verdict replaced; quote verified in cited excerpt |
| 6 | region_edema | guideline | The model's edema region is inconsistent with the guideline criterion for lying around the tumor core. | - | INSUFFICIENT EVIDENCE | INSUFFICIENT EVIDENCE | invalid verdict replaced; no valid [DOC n] cited |
| 7 | region_edema | guideline | Peritumoral edema is a recognized imaging feature discussed in guidelines. | [DOC 1] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 8 | region_non_enhancing_core | metrics | The model did not predict any non-enhancing tumor core, which was present in the ground truth (0.828 mL). | - | NOT SUPPORTED | NOT SUPPORTED | not machine-verified (see code-computed tables) |
| 9 | region_non_enhancing_core | rule | The criterion that necrotic or non-enhancing core is darker on contrast T1 than enhancing tumor was not testable for the model. | - | INSUFFICIENT EVIDENCE | INSUFFICIENT EVIDENCE | invalid verdict replaced; not machine-verified (see code-computed tables) |
| 10 | region_non_enhancing_core | guideline | Lack of enhancement is a recognized imaging feature in guidelines. | [DOC 2] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 11 | case_specific | metrics | The whole tumor region achieved a Dice score of 0.7335, which is partially supported. | - | PARTIALLY SUPPORTED | PARTIALLY SUPPORTED | not machine-verified (see code-computed tables) |
| 12 | case_specific | metrics | The tumor core region achieved a Dice score of 0.8511, which is supported. | - | SUPPORTED | SUPPORTED | not machine-verified (see code-computed tables) |
| 13 | clinical_correlation | guideline | Pathologic analysis and radiologist review remain the standard of care for brain tumor diagnosis. | [DOC 8] | SUPPORTED | SUPPORTED | quote verified in cited excerpt |
| 14 | segmentation_limitations | rule | Automated segmentation outputs are not clinical diagnoses and require confirmation. | - | SUPPORTED | SUPPORTED | not machine-verified (see code-computed tables) |

### Guideline coverage per topic
| Topic | Guideline coverage |
|---|---|
| region_edema | [DOC 1], [DOC 2] |
| region_non_enhancing_core | [DOC 3], [DOC 4] |
| region_enhancing_tumor | [DOC 5], [DOC 4] |
| segmentation_limitations | [DOC 6], [DOC 7] |
| clinical_correlation | [DOC 8], [DOC 2] |
| case_pattern | [DOC 8], [DOC 5] |

## 6. Visual observations
The MRI overlay images show the model's enhancing tumor (yellow) largely aligning with the ground truth enhancing tumor across axial, coronal, and sagittal planes (e.g., axial #13, coronal #42, sagittal #50, axial #15). The model's prediction pixels for enhancing tumor are slightly higher than ground truth in these slices. However, the model predicted peritumoral edema (green) in several slices (e.g., coronal #42, sagittal #50, axial #38), while the ground truth shows no edema in any of the provided slices. Conversely, the model did not predict any non-enhancing core (red), despite the ground truth showing its presence in multiple slices (e.g., axial #13, coronal #42, sagittal #50, axial #15).

## 7. Discrepancies and limitations
The model predicted enhancing tumor without a non-enhancing/necrotic core, while the ground truth contained non-enhancing core that the model missed. This resulted in low agreement for non-enhancing core (Dice 0.0). Additionally, the model predicted edema which was absent in the ground truth, indicating a false positive and leading to low agreement (Dice 0.0). The model's edema region was also inconsistent with the guideline criterion for lying around the tumor core. General limitations include that mean confidence does not establish segmentation accuracy, the class mapping requires confirmation from the training code, and this output is not a clinical diagnosis.

## 8. Overall conclusion (not a diagnosis)
The model demonstrated strong performance in segmenting the enhancing tumor region (Dice 0.8316) and the overall tumor core (Dice 0.8511), with its enhancing tumor consistent with guideline criteria for brightness on contrast T1. However, significant discrepancies were observed: the model completely missed the non-enhancing tumor core present in the ground truth and falsely predicted peritumoral edema where none was present in the ground truth, and this predicted edema was not consistently located around the tumor core. These findings underscore the inherent limitations of automated segmentation, particularly in differentiating all tumor sub-regions, and highlight the critical need for comprehensive radiologist review and clinical correlation to ensure accurate diagnosis and patient management.

## 9. Automatic verification warnings
- Numbers in the LLM text not found in the evidence: 0.909, 1.247, 79.9
- Self-audit flagged 1 statement(s); see Appendix D.

## Appendix A: Guideline excerpts used
- [DOC 1] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.8 (dense 0.539, tfidf 0.117)
- [DOC 2] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.7 (dense 0.53, tfidf 0.102)
- [DOC 3] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.7 (dense 0.538, tfidf 0.058)
- [DOC 4] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.9 (dense 0.507, tfidf 0.042)
- [DOC 5] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.10 (dense 0.611, tfidf 0.188)
- [DOC 6] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.5 (dense 0.388, tfidf 0.056)
- [DOC 7] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.5 (dense 0.38, tfidf 0.064)
- [DOC 8] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).txt p.12 (dense 0.566, tfidf 0.047)

### Retrieved guideline figures (cross-modal search)
- [FIG 1] zj4928 (1).pdf p.6 (score 0.834, via overlay image)
- [FIG 2] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).pdf p.10 (score 0.824, via overlay image)
- [FIG 3] zj4928 (1).pdf p.9 (score 0.334, via text query: region_enhancing_tumor)
- [FIG 4] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).pdf p.7 (score 0.334, via text query: region_enhancing_tumor)
- [FIG 5] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).pdf p.9 (score 0.329, via text query: region_edema)
- [FIG 6] johnson-et-al-2022-a-radiologist-s-guide-to-the-2021-who-central-nervous-system-tumor-classification-part-i-key (1).pdf p.8 (score 0.328, via text query: region_edema)

## Appendix B: Overlay images
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00009-000\overlays_v2\t1c_multiplane_overlay.png
- C:\Users\sanja\OneDrive\Pictures\my projects\Desktop\cerebra\data\inference_results\BraTS-SSA-00009-000\overlays_v2\t2f_multiplane_overlay.png

## Appendix C: Slice facts
```json
[
  {
    "panel": "axial (max tumor) #13",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 0,
      "enhancing_tumor": 390
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 13,
      "edema": 0,
      "enhancing_tumor": 312
    }
  },
  {
    "panel": "coronal (max tumor) #42",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 16,
      "enhancing_tumor": 342
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 23,
      "edema": 0,
      "enhancing_tumor": 278
    }
  },
  {
    "panel": "sagittal (max tumor) #50",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 142,
      "enhancing_tumor": 269
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 30,
      "edema": 0,
      "enhancing_tumor": 175
    }
  },
  {
    "panel": "axial 25% of extent #15",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 0,
      "enhancing_tumor": 357
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 19,
      "edema": 0,
      "enhancing_tumor": 291
    }
  },
  {
    "panel": "axial 75% of extent #38",
    "prediction_pixels": {
      "non_enhancing_core": 0,
      "edema": 69,
      "enhancing_tumor": 0
    },
    "ground_truth_pixels": {
      "non_enhancing_core": 0,
      "edema": 0,
      "enhancing_tumor": 0
    }
  }
]
```

## Appendix D: Self-audit (LLM, text evidence only)
```json
{
  "unsupported_statements": [
    {
      "statement": "These findings underscore the inherent limitations of automated segmentation, particularly in differentiating all tumor sub-regions, and highlight the critical need for comprehensive radiologist review and clinical correlation to ensure accurate diagnosis and patient management.",
      "reason": "The phrase 'critical need for comprehensive radiologist review and clinical correlation to ensure accurate diagnosis and patient management' reads as treatment advice and a recommendation for clinical practice, which goes beyond factual reporting of model performance or limitations. While evidence states the model output is not a clinical diagnosis and that pathologic analysis is the standard of care for diagnosis, the report's statement is prescriptive regarding patient management."
    }
  ],
  "summary": "One statement in the 'overall_conclusion' section was identified as reading like treatment advice or a recommendation for clinical practice, specifically regarding the 'critical need' for radiologist review and clinical correlation for 'accurate diagnosis and patient management'. All other statements in the report are supported by the provided evidence."
}
```
