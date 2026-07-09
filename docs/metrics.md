# Core Math Formulas & Quantitative Metrics

## A. Statistical Fairness Metrics

Let \(f_\theta\) be the classifier, \(G\) the set of racial groups (White, Black, Asian, Other), and \(\hat{Y}\) the predicted label with \(\hat{Y}=1\) the positive class (male in the gender task).

### Demographic Parity Gap (DPG)

\[
\mathrm{DPG}(f_\theta) = \max_{g_1, g_2 \in G} \left| P(\hat{Y}=1 \mid G=g_1) - P(\hat{Y}=1 \mid G=g_2) \right|
\]

### Equal Opportunity Gap (EOG)

\[
\mathrm{EOG}(f_\theta) = \max_{g_1, g_2 \in G} \left| P(\hat{Y}=1 \mid Y=1, G=g_1) - P(\hat{Y}=1 \mid Y=1, G=g_2) \right|
\]

### Accuracy Parity Gap (APG)

\[
\mathrm{APG}(f_\theta) = \max_{g_1, g_2 \in G} \left| \mathrm{Acc}(g_1) - \mathrm{Acc}(g_2) \right|
\]

**Code:** `evaluation/fairness_metrics.py`

---

## B. Novel Quantitative Attribution Metrics

Automated spatial alignment rules using MTCNN convex-hull masks (Face=1, Background=0).

### Intersection over Union with Facial Regions (\(\mathrm{IoU}_{face}\))

Overlap between the **top 30%** highest-attention pixels and the binary face mask:

\[
\mathrm{IoU}_{face} = \frac{|A_{top} \cap F|}{|A_{top} \cup F|}
\]

where \(A_{top}\) = top 30% attention pixels, \(F\) = MTCNN face region.

**Code:** `compute_iou_face()` in `explainability/attribution_metrics.py`

### Face-to-Background Attention Ratio (FBAR)

\[
\mathrm{FBAR} = \frac{\sum_{p \in F} A(p)}{\sum_{p \notin F} A(p)}
\]

on normalized attribution map \(A\). **Threshold:** \(\mathrm{FBAR} < 1.5\) flags **problematic background dependency** (`background_dependency=True`).

**Code:** `compute_fbar()` in `explainability/attribution_metrics.py`

### Attention Consistency Across Groups (AC)

Normalized L2 distance between attribution maps of **matched samples** (same gender label) across race pairs:

\[
d(A_1, A_2) = \frac{\| \hat{A}_1 - \hat{A}_2 \|_2}{\| \hat{A}_1 \|_2 + \| \hat{A}_2 \|_2}
\]

\(\mathrm{AC}(g_1, g_2)\) = mean distance over matched pairs; high AC ⇒ inconsistent spatial strategy across ethnicity.

**Code:** `explainability/attention_consistency.py` → `outputs/.../attention_consistency.json`

---

## C. Empirically Calibrated Decision Rules

Pilot-calibrated thresholds flag automated bias anomalies:

| Rule | Condition | Threshold | Meaning |
|------|-----------|-----------|---------|
| Inter-group IoU disparity | \(\Delta\mathrm{IoU} > \tau_{\mathrm{IoU}}\) | **0.15** | Face-focus precision differs across race |
| Insufficient face-focus | \(\mathrm{FBAR} < \tau_{\mathrm{FBAR}}\) | **1.5** | Background outweighs facial features |
| Attention dissimilarity | \(\mathrm{AC} < \tau_{\mathrm{AC}}\) | **0.7** | Inconsistent saliency patterns across ethnicity |

\[
\Delta\mathrm{IoU} = \max_{g_1,g_2 \in G} \left| \overline{\mathrm{IoU}}_{face}(g_1) - \overline{\mathrm{IoU}}_{face}(g_2) \right|
\]

**AC** is a consistency *similarity* score in \([0,1]\) ( \(1 -\) mean normalized L2 distance on matched samples). Low AC ⇒ dissimilarity.

**Code:** `evaluation/fairness_metrics.py` → `outputs/.../bias_anomalies.json`

## D. Mechanism Linking

Mechanism linking is performed in `scripts/explain.py` and `evaluation/evaluation_pipeline.py`; outputs land in `outputs/mechanism_report/`.
