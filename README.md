# TransCanNet: A Fold-Isolated Compact Transformer for Explainable Cancer Classification from Gene Expression

TransCanNet is a leakage-controlled, explainable deep learning pipeline for cancer classification from high-dimensional transcriptomic expression profiles ($G \gg N$). The framework combines fold-isolated standardization, two-stage statistical feature screening (ANOVA $F$-test followed by mutual-information refinement to $F = 256$ gene tokens), training-only class-imbalance correction (BorderlineSMOTE / SMOTE and Gaussian perturbation), a compact one-block gene-token transformer, and multi-method post-hoc explainability (Expected Gradients, Integrated Gradients, attention rollout, and cross-dataset recurrent gene aggregation).

---

## Key Results Summary

Evaluated across **73 curated CuMiDa microarray datasets** (12,620–54,675 measured features) and **17 independently curated BARRA:CuRDa RNA-seq datasets** (58,148–58,735 measured features) under stratified cross-validation:

| Collection | Datasets | Mean Accuracy | Mean Weighted F1 | Mean ROC-AUC | Mean G-Mean | Binary Trainable Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CuMiDa** | 73 | 0.9314 | 0.9279 | 0.9432 | 0.9067 | 86,977 |
| **BARRA:CuRDa** | 17 | 0.8937 | 0.8791 | 0.8778 | 0.8248 | 154,977 |

In the Benjamini–Hochberg false-discovery-rate (FDR) statistical audit against uniform chance ($1/C_d$), fold-level performance exceeded uniform chance after correction for **73 of 73 CuMiDa datasets** and **15 of 17 BARRA:CuRDa datasets**.

---

## Pipeline Overview

1. **Dataset Loading & Auditing**: Removes sample identifier columns (`samples`, `sample`, `ID`, `id`, `Unnamed: 0`), coerces expression measurements to numeric form, and audits sample size $N_d$, dimensionality $G_d$, class count $C_d$, and imbalance ratio $\rho_d$.
2. **Strict Fold Isolation & Scaling**: Fits median imputation and zero-degrees-of-freedom standardization ($\mu_j^{(k)}, \sigma_j^{(k)}$) strictly on each training fold $\mathcal{D}_{\mathrm{tr}}^{(k)}$ and applies those parameters to $\mathcal{D}_{\mathrm{val}}^{(k)}$.
3. **Two-Stage Feature Selection**: Screens the top $K$ features via one-way ANOVA $F$-statistics ($K=2000$ for CuMiDa; $K=2500$ for BARRA:CuRDa) and selects the final $F=256$ features using non-parametric mutual information inside each training fold.
4. **Training-Only Imbalance Augmentation**: Applies adaptive BorderlineSMOTE / SMOTE followed by conservative zero-mean Gaussian perturbation ($\sigma_{\mathrm{aug}} = 0.03$) exclusively to the selected training-fold vectors.
5. **Compact Gene-Token Transformer**: Projects each scalar gene value into a $d$-dimensional token embedding ($t_{ij} = x_{ij}\mathbf{w}_j + \mathbf{b}_j$), adds learned feature-position embeddings $\mathbf{P} \in \mathbb{R}^{F \times d}$, and applies a pre-normalized residual transformer encoder block ($L=1$; $d=64, M=8$ for CuMiDa; $d=96, M=4$ for BARRA:CuRDa) followed by mean pooling and a GELU classifier head.
6. **Composite Validation Selection**: Selects the best checkpoint per fold using $S_{\mathrm{fold}} = 0.45\,\mathrm{F1}_w + 0.35\,\mathrm{GMean} + 0.20\,\mathrm{Acc}$.
7. **Statistical Auditing & Explainability**: Computes 2,000-replicate bootstrap 95% confidence intervals, Benjamini–Hochberg FDR-corrected chance audits, Kruskal–Wallis and Spearman rank-correlation diagnostics, Expected Gradients, Integrated Gradients, attention rollout, UMAP embeddings, and cross-dataset recurrent gene tables.

---

## Repository Structure

| Path | Description |
| --- | --- |
| `run_transcannet_advanced.py` | End-to-end training, evaluation, and XAI script for the 73 CuMiDa microarray datasets. |
| `run_barracurda_advanced.py` | End-to-end training, evaluation, and XAI script for the 17 BARRA:CuRDa RNA-seq datasets. |
| `postprocess_existing_advanced_outputs.py` | Post-processing statistical audit and summary generator operating on saved fold outputs without retraining. |
| `run_transcannet_advanced_gpu.ps1` | PowerShell helper script for GPU execution of the CuMiDa workflow. |
| `run_barracurda_advanced_gpu.ps1` | PowerShell helper script for GPU execution of the BARRA:CuRDa workflow. |
| `TransCanNet_Pipeline.ipynb` | Core TransCanNet interactive Jupyter notebook. |
| `TransCanNet_Pipeline_Advanced.ipynb` | Advanced CuMiDa training, tuning, and XAI interactive notebook. |
| `TransCanNet_BarraCurda_Advanced.ipynb` | Advanced BARRA:CuRDa external evaluation and XAI interactive notebook. |
| `TransCanNet_Pipeline_GPU_XAI.ipynb` | GPU-accelerated explainable AI and attribution visualization notebook. |
| `tables/` | Exported CSV tables containing per-dataset metrics, bootstrap 95% confidence intervals, statistical audits, and recurrent XAI genes. |
| `images/` | Architecture diagram, statistical chance-audit plots, recurrent SHAP gene plots, training curves, confusion/ROC panels, and UMAP visualizations. |

---

## Environment & Installation

### Prerequisites
- Python 3.9+
- PyTorch (CPU or CUDA-enabled GPU)

### Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Data Preparation

The datasets analysed by this pipeline are publicly available from:
- **NCBI Gene Expression Omnibus (GEO)**: https://www.ncbi.nlm.nih.gov/geo
- **CuMiDa (Curated Microarray Database)**: https://sbcb.inf.ufrgs.br/cumida
- **BARRA:CuRDa (Curated RNA-seq Database)**: https://sbcb.inf.ufrgs.br/barracurda

Place the downloaded CuMiDa CSV files in your local dataset directory (configured via `--data-dir` or the top-level path constant in `run_transcannet_advanced.py`) and the BARRA:CuRDa CSV files in the corresponding external dataset directory (`run_barracurda_advanced.py`).

---

## How to Run the Code

### 1. Run the CuMiDa Pipeline (73 Microarray Datasets)
```bash
python run_transcannet_advanced.py
```
Or on Windows with GPU acceleration:
```powershell
.\run_transcannet_advanced_gpu.ps1
```

### 2. Run the BARRA:CuRDa External Pipeline (17 RNA-seq Datasets)
```bash
python run_barracurda_advanced.py
```
Or on Windows with GPU acceleration:
```powershell
.\run_barracurda_advanced_gpu.ps1
```

### 3. Regenerate Aggregate Statistical Audits & Summary Tables from Saved Outputs
To run the Benjamini–Hochberg FDR statistical audit, 2,000-replicate bootstrap confidence intervals, and recurrent XAI feature aggregation on saved outputs without retraining:
```bash
python postprocess_existing_advanced_outputs.py
```

### 4. Interactive Notebooks
Launch Jupyter Lab or Jupyter Notebook to step through the pipeline interactively:
```bash
jupyter lab
```
Open `TransCanNet_Pipeline_Advanced.ipynb` (CuMiDa) or `TransCanNet_BarraCurda_Advanced.ipynb` (BARRA:CuRDa).

---

## Authors

- **Hasnain Younis** — Department of Computer Science, COMSATS University Islamabad, Lahore Campus, Pakistan
- **Muhammad Sharjeel** — Department of Computer Science, COMSATS University Islamabad, Lahore Campus, Pakistan
- **Muhammad Azeem** — School of Computer Science and Information Technology, University College Cork, Cork, Ireland
- **Hoang D. Nguyen** — School of Computer Science and Information Technology, University College Cork, Cork, Ireland
- **Rosane Minghim** — School of Computer Science and Information Technology, University College Cork, Cork, Ireland
- **Haseeb Younis** *(Corresponding Author: `haseeb.younis@ucc.ie`)* — School of Computer Science and Information Technology, University College Cork, Cork, Ireland

---

## License

This project is released under the [MIT License](LICENSE).
