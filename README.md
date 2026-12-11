# BrainDNN: Better Audio Representations Are More Brain-Like

Official code repository for:

> **Better audio representations are more brain-like: linking model-brain alignment with performance in downstream auditory tasks**  
> Leonardo Pepino, Pablo Riera, Juan Kamienkowski, and Luciana Ferrer

- **Interactive Results Dashboard:** https://brainaudio.latentsound.com/
- **Precomputed Summary Results (HuggingFace):** https://huggingface.co/datasets/lpepino/braindnn-results

This repository evaluates 36 audio models (35 neural networks spanning convolutional, recurrent, and self-supervised transformer architectures plus a spectro-temporal baseline) on three human auditory fMRI datasets — **NH2015** (Norman-Haignere et al., 2015), **B2021** (Boebinger et al., 2021), and **Courtois NeuroMod *Friends*** (Algonauts 2025) — using voxel-/parcel-wise Ridge regression and cross-validated Representational Similarity Analysis (CV-RSA), and relates brain alignment to performance on six **HEAREval** downstream auditory tasks.

---

## 1. Installation

```bash
# 1. Clone this repository
git clone https://github.com/mrpep/braindnn.git
cd braindnn

# 2. Create and activate the conda environment
conda env create -f environment.yml
conda activate braindnn

# 3. Install invariant (audio feature extraction library) and apply its model patches
git clone --recursive https://github.com/mrpep/invariant.git
cd invariant && bash install.sh && pip install -e . && cd ..

# 4. Install braindnn
pip install -e .
```

> **Note:** If you only want to reproduce the paper figures and tables from the precomputed summary results (~12 MB), you do **not** need `invariant` or a GPU — simply install the lightweight Python dependencies (`numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`, `nilearn`, `nibabel`, `huggingface-hub`, `jupyter`) and follow Section 2 below.

---

## 2. Quick Start: Reproduce All Paper Figures & Table 1 (< 1 min, CPU-only)

Precomputed summary results for all 36 models across NH2015, B2021, CNeuroMod, HEAREval, pretraining checkpoints, and annex analyses (~12 MB) are hosted on HuggingFace:

```bash
# Download lightweight precomputed summary results (~12 MB)
python scripts/download_data.py --results_only --hf_repo lpepino/braindnn-results
```

Then regenerate **every figure in the paper (Figures 2–8, Annex Figures S1–S6) and Table 1** either via the notebook:

```bash
jupyter notebook notebooks/results.ipynb
```

or from the command line:

```bash
python src/run_full_analysis.py --analysis figures \
    --results_dir outputs/paper_results \
    --fig_dir outputs/figures
```

---

## 3. Running the Full Pipeline from Scratch

### 3.1 Download Raw Datasets

- **NH2015, B2021 & HEAREval (~70 GB):**
  ```bash
  python scripts/download_data.py --neural=True --heareval=True
  ```
- **Courtois NeuroMod *Friends* (Algonauts 2025):**
  ```bash
  python scripts/download_cneuromod.py --output_dir data/cneuromod
  ```

You can override default paths via CLI flags (`--data_dir`, `--cneuromod_dir`, `--results_dir`) or environment variables (`BRAINDNN_DATA_DIR`, `CNEUROMOD_DIR`, `BRAINDNN_RESULTS_DIR`).

### 3.2 Unified CLI Runner (`src/run_full_analysis.py`)

All extraction, modeling, noise-ceiling, and robustness analyses are accessible through a single CLI runner:

```bash
# Extract activations + Ridge regression + CV-RSA + HEAREval on NH2015 & B2021
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python src/run_full_analysis.py \
    --model BEATs_iter3 --dataset natural_sounds \
    --extract --regression --rsa --downstream \
    --output_dir results

# Extract causal last-TR activations + alpha-extended Ridge + CV-RSA on CNeuroMod
python src/run_full_analysis.py \
    --model BEATs_iter3 --dataset cneuromod \
    --extract --regression --rsa \
    --cneuromod_dir data/cneuromod --output_dir results

# Compute leave-one-subject-out (LOSO) inter-subject noise ceilings on CNeuroMod
python src/run_full_analysis.py \
    --dataset cneuromod --toplines \
    --cneuromod_dir data/cneuromod --output_dir results

# Run exhaustive One-Model-Per-Family (OMPF) robustness & Table 1 correlations
python src/run_full_analysis.py --analysis ompf --results_dir outputs/paper_results
```

The list of all 36 evaluated models is defined in `PAPER_MODELS` inside `src/specs.py`.

---

## 4. Repository Structure

```text
braindnn/
├── README.md
├── pyproject.toml
├── environment.yml
├── lists/
│   └── stratified-fold-assignment.pkl
├── scripts/
│   ├── download_data.py          # Download HF precomputed results and/or NH2015/B2021/HEAREval
│   └── download_cneuromod.py     # Download CNeuroMod Friends (Algonauts 2025)
├── notebooks/
│   └── results.ipynb             # Reproduces Figures 2–8, Annex Figures S1–S6, and Table 1
└── src/
    ├── config.py                 # Centralized paths (env vars / CLI overrides)
    ├── specs.py                  # 36-model registry, layer maps, families, parameter counts
    ├── data.py                   # NH2015 / B2021 / NH2015comp data loaders
    ├── cneuromod_data.py         # CNeuroMod Friends HDF5 + audio loader
    ├── metrics.py, hyper.py, learning.py, ridge_grid.py
    ├── cneuromod_extractors.py   # Batched last-TR extractors (EnCodecMAE 4s & BrainDNN models)
    ├── get_stimuli_activations.py
    ├── run_voxel_regression.py
    ├── run_rsa.py                # Unified CV-RSA (NH2015, B2021, CNeuroMod)
    ├── run_cneuromod_toplines.py # LOSO Ridge & RSA noise ceilings
    ├── run_downstream.py         # HEAREval 6-task evaluation
    ├── run_dynamic_analysis.py   # EnCodecMAE 0–100k pretraining dynamics
    ├── analyses.py               # OMPF subsampling & Table 1
    ├── run_full_analysis.py      # Single unified CLI entry point
    ├── plot_utils.py             # Core lollipop & component plotting primitives
    ├── paper_figures.py          # Facade to regenerate all paper figures
    └── figures/                  # Modular publication figure generators
```
