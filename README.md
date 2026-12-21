# PhysioFusionNet — Mosambi Microwave Sensing & Multimodal Classification

Code and evaluation outputs for the study:\
**"An integrated microwave sensing and multimodal signal-image processing framework for classifying volumetric-density-defined Mosambi fruit groups."**

This repository provides the reproducible PyTorch and scikit-learn pipeline used to classify 150 *Mosambi* (*Citrus limetta*) specimens into two volumetric-density-defined groups (**Quality Group A / `Grade_A`**, `n = 70`; **Quality Group B / `Grade_B`**, `n = 80`) using paired multi-angle microwave scattering matrices (`4.1–5.0 GHz`, `40` angular projections, `38` frequency points) and Delay-Multiply-and-Sum (DMAS) spatial microwave-response maps.

---

## Repository Structure

```text
.
├── Code/
│   └── MWI_code.ipynb                     # Complete training, ablation & evaluation pipeline
├── Dataset/                               # Paired .npy scattering arrays & DMAS images
│   ├── Grade_A/                           # Quality Group A (n = 70; label = 1)
│   └── Grade_B/                           # Quality Group B (n = 80; label = 0)
│                                          # (Host large raw files on Zenodo/OSF and add DOI below)
├── MWI_unified_comprehensive_evaluation/  # Generated evaluation outputs & fold checkpoints
│   ├── Comprehensive_Journal_Ablation_Report.csv
│   ├── Detailed_Per_Fold_Metrics_Report.csv
│   └── Statistical_Significance_Validation_Report.csv
└── README.md
```

---

## Evaluated Models (Shuffled 5-Fold Cross-Validation)

All 10 configurations reported in **Table 4** of the manuscript match `Comprehensive_Journal_Ablation_Report.csv` verbatim.

| Code Track Name | Manuscript Table 4 Model | Val. Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Benchmark_1D_LSTM_Only` | BiLSTM scattering-sequence benchmark | 74.00 ± 3.27 | 70.09 ± 6.41 | 77.16 ± 9.89 | 72.94 ± 4.95 | 0.8326 ± 0.0429 |
| `Benchmark_2D_ResNet18_Only` | ResNet-18 DMAS-image benchmark | 80.00 ± 5.58 | 78.57 ± 4.56 | 79.65 ± 5.60 | 78.91 ± 3.35 | 0.9083 ± 0.0225 |
| `Benchmark_ResNet18_BiLSTM_Full_Concat` | BiLSTM–ResNet-18 concatenation benchmark | 78.00 ± 6.18 | 74.80 ± 6.45 | 78.79 ± 9.68 | 76.57 ± 7.30 | 0.8882 ± 0.0266 |
| `Baseline_1D_Signals_Only` | Residual CNN scattering-only model | 78.00 ± 2.67 | 75.55 ± 7.87 | 79.15 ± 9.47 | 76.57 ± 3.63 | 0.8974 ± 0.0259 |
| `Baseline_2D_Images_Only` | MobileNetV3-Small DMAS-image-only model | 76.67 ± 2.98 | 70.94 ± 6.23 | 85.10 ± 13.00 | 76.50 ± 5.19 | 0.8637 ± 0.0318 |
| `Fusion_Without_Cross_Attention` | Direct-concatenation fusion model | 78.67 ± 3.40 | 77.97 ± 8.36 | 78.27 ± 10.20 | 77.09 ± 2.71 | 0.8808 ± 0.0256 |
| `Proposed_PhysioFusionNet_Full` | **PhysioFusionNet** | **81.33 ± 3.40** | **75.62 ± 3.29** | **88.55 ± 5.12** | **81.45 ± 2.63** | **0.9009 ± 0.0138** |
| `SVM` | RBF support vector machine | 73.33 ± 4.22 | 66.34 ± 7.90 | 88.47 ± 7.20 | 75.22 ± 4.06 | 0.8845 ± 0.0075 |
| `Decision_Tree` | Decision tree | 72.67 ± 5.33 | 75.52 ± 10.22 | 61.58 ± 12.25 | 66.93 ± 7.79 | 0.8237 ± 0.0705 |
| `Random_Forest` | Random forest | 78.00 ± 4.52 | 75.77 ± 7.23 | 77.22 ± 7.46 | 76.18 ± 5.59 | 0.8872 ± 0.0184 |

*Note:* `Comprehensive_Journal_Ablation_Report.csv` uses `Test *` column headers for the held-out validation fold metrics and also includes training metrics and 95% confidence intervals.

---

## Requirements

* Python 3.11+
* `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `Pillow`

```bash
pip install torch torchvision numpy pandas scikit-learn scipy Pillow
```

---

## How to Reproduce

1. Place paired files under `Dataset/Grade_A/` and `Dataset/Grade_B/`. Each specimen must have a matching numbered:
   * `.npy` scattering matrix of shape `(80, 38)` (alternating rows: even = real, odd = imaginary, converted to magnitude and phase `[2, 40, 38]`).
   * `.png` / `.jpg` / `.jpeg` DMAS spatial response map (resized to `128 × 128 × 3` RGB).
2. In `Code/MWI_code.ipynb`, update `DATA_PATH` in the final execution block to point to your local dataset directory (e.g., `"./Dataset"`).
3. Run the notebook from top to bottom. Outputs are saved to `./MWI_unified_comprehensive_evaluation/`:
   * `Comprehensive_Journal_Ablation_Report.csv` — mean ± SD and 95% CI summary across all 10 models
   * `Detailed_Per_Fold_Metrics_Report.csv` — per-fold metrics for folds 0–4
   * `Statistical_Significance_Validation_Report.csv` — paired two-sided Student's *t*-tests vs. `Proposed_PhysioFusionNet_Full`
   * `best_model_<track>_fold<k>.pth` — lowest-validation-loss checkpoint per fold (excluded from Git via `.gitignore`)

---

## Key Methodological Notes

* **Cross-Validation & Checkpoint Selection:** Evaluation uses shuffled, non-stratified 5-fold cross-validation (`random_state=42`, `120` training / `30` validation specimens per fold). Because neural-network checkpoints are selected by lowest validation loss on the same held-out fold, reported values are **validation-guided within-dataset estimates** rather than independent external test results.
* **PhysioFusionNet Fusion Block:** Uses bidirectional four-head, single-token `Q/K/V` projections with residual output connections. Because each modality contributes a single token per head, the softmax weight is identically `1`, meaning the block performs projected-value exchange rather than adaptive multi-token attention.
* **Conventional ML Baselines:** Flattened `80 × 38` raw scattering arrays and resized `128 × 128 × 3` RGB DMAS images are concatenated and reduced via PCA (retaining 95% variance) **fitted strictly inside each training fold** before evaluating the RBF SVM (`C=1.0`), Decision Tree (`max_depth=4`), and Random Forest (`100` trees, `max_depth=4`).
* **Statistical Comparisons:** Reported paired *t*-test and exact Wilcoxon signed-rank statistics across the 5 overlapping folds are exploratory summaries, not confirmatory evidence of population-level superiority.

---

## Data Availability & Citation

Raw microwave scattering arrays and DMAS maps supporting this study will be archived in a persistent repository (Zenodo / OSF). Replace the placeholder below once the DOI is issued:

* **Dataset Availibility:** `Available in Dataset.rar` *(placeholder)*
Wherever you use this dataset or code, please cite our work and do not forget to give us proper credit.
