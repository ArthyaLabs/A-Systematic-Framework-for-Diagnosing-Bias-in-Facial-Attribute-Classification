# Paper Cheat Sheet + Code Map

**Title:** A Systematic Framework for Diagnosing Bias in Facial Attribute Classification: Combining Statistical Fairness Metrics with Quantitative Explainable AI

---

## One-sentence pitch

Fairness metrics show *that* bias exists; **IoU + FBAR + AC** on GradCAM maps show *why* (face vs background vs inconsistent attention across race).

---

## Key numbers (memorize)

| Item | Value |
|------|------:|
| FairFace images | 100,000+ |
| CelebA images | 200,000+ |
| CelebA attributes | 40 |
| Input resolution | 224 × 224 |
| Train / Val / Test | 70% / 15% / 15% |
| Models | 4 |
| Fairness metrics | DPG, EOG, APG |
| XAI methods (paper) | SHAP, LIME, GradCAM |
| τ_IoU (ΔIoU) | **0.15** |
| τ_FBAR | **1.5** |
| τ_AC | **0.7** |
| GradCAM pixel cutoff | **top 30%** (70th percentile) |

---

## Formulas

**DPG** = max\_{g₁,g₂} |P(Ŷ=1|G=g₁) − P(Ŷ=1|G=g₂)|

**EOG** = max\_{g₁,g₂} |P(Ŷ=1|Y=1,G=g₁) − P(Ŷ=1|Y=1,G=g₂)|

**APG** = max\_{g₁,g₂} |Acc(g₁) − Acc(g₂)|

**IoU_face** = |A_top ∩ F| / |A_top ∪ F|  (A_top = top 30% attention, F = MTCNN mask)

**FBAR** = Σ attention in face / Σ attention in background

**AC** = similarity in [0,1]; flag if **AC < 0.7**

**Bias if ANY:** ΔIoU > 0.15 **OR** FBAR < 1.5 **OR** AC < 0.7

---

## Architectures

| Paper name | Config key |
|------------|------------|
| ResNet-18 | `resnet18` |
| EfficientNet-B0 | `efficientnet_b0` |
| MobileNetV3-Small | `mobilenet_v3_small` |
| Swin Transformer Tiny | `swin_t` |

---

## How to run

### Presentation / interview demo (~2 min)

```powershell
cd c:\Users\sanka\OneDrive\Documents\facialbias
.\.venv\Scripts\activate
python scripts\run_pilot.py
```

**Show:** `outputs\fairface\resnet18\study_report.md`

### Full paper replication (real FairFace + CelebA)

```powershell
# 1. Download datasets → data/fairface, data/celeba (see data/README.md)
python scripts\preprocess.py --config config\study.yaml
python scripts\run_study.py --config config\study.yaml
```

**Show:** `outputs\cross_dataset_summary.csv` + per-arch `study_report.md`

---

## Code map (paper → repository)

| Paper concept | Code location |
|---------------|---------------|
| FairFace ingest + 70/15/15 split | `src/data/fairface.py`, `src/data/splits.py` |
| CelebA transfer | `src/data/celeba.py`, `src/pipeline/evaluate.py` |
| MTCNN convex hull mask | `src/data/mtcnn_masks.py` |
| 4 architectures | `src/models/classifier.py` |
| DPG / EOG / APG | `src/fairness/metrics.py` |
| Precision / Recall / F1 | `src/fairness/classification.py` |
| GradCAM | `src/attribution/methods.py` |
| IoU, FBAR | `src/attribution/quantitative.py` |
| Attention Consistency | `src/attribution/consistency.py` |
| Layer C thresholds | `src/analysis/decision_rules.py` |
| Mechanism linking | `src/analysis/mechanism.py` |
| Study report | `src/pipeline/report.py` → `study_report.md` |
| Formulas doc | `docs/metrics.md` |

---

## Implementation status

| Paper item | Status |
|------------|--------|
| FairFace / CelebA pipeline | Ready (needs dataset download) |
| 4 architectures | Implemented |
| DPG, EOG, APG | Implemented |
| IoU, FBAR, AC + thresholds | Implemented |
| GradCAM → novel metrics | **Primary path** (drives IoU/FBAR/AC) |
| SHAP, LIME | Listed in paper; **not wired** in pipeline yet — cite as supplementary qualitative XAI |
| 224×224, ImageNet pretrain | `config/pilot.yaml`, `config/study.yaml` |

**Interview line for SHAP/LIME:** “GradCAM provides spatial maps for IoU and FBAR; SHAP and LIME are included in the framework for complementary feature-level analysis—the quantitative audit uses thresholded GradCAM.”

---

## Interview Q&A (short answers)

**Why not only fairness metrics?**  
They measure disparity, not mechanism. Two models with the same DPG can fail for different reasons (background vs weak face features).

**Why MTCNN masks?**  
Removes subjective face bounding boxes; convex hull over landmarks gives reproducible Face=1 / Background=0.

**Why four architectures?**  
Isolate inductive bias: CNNs vs ViT; paper finding—transformers can be more accurate but with larger fairness gaps and more background reliance.

**Why CelebA?**  
Train on FairFace, test on CelebA to measure dataset shift, not just in-domain accuracy.

**What triggers a bias flag?**  
Any of: ΔIoU > 0.15, FBAR < 1.5, AC < 0.7 (calibrated on pilot data).

---

## Files to open in a demo

1. `outputs/fairface/resnet18/study_report.md` — main narrative  
2. `outputs/fairface/resnet18/bias_anomalies.json` — Layer C flags  
3. `outputs/fairface/resnet18/attribution_metrics.csv` — per-image IoU, FBAR  
4. `docs/metrics.md` — equations if asked  
