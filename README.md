<div align="center">

# 🌊 Marmara-Fusion

### A Physics-Guided Self-Supervised Multimodal AI Framework for Seismic Gap State Estimation Along the Main Marmara Fault

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.xxxx%2Fxxxxx-orange)](https://doi.org/)
[![Paper](https://img.shields.io/badge/Paper-Earth%20%26%20Planetary%20Science%20Letters-red)](https://doi.org/)

**Shaheen Mohammed Saleh Ahmed**<sup>1,2,\*</sup>, **Hakan Güneyli**<sup>2</sup>, **Hatice Karakilcik**<sup>3</sup>

<sup>1</sup> Geology Department, College of Science, Kirkuk University, Kirkuk, Iraq  
<sup>2</sup> Geology Department, Faculty of Engineering, Çukurova University, Adana, Turkey  
<sup>3</sup> Geology Department, Faculty of Engineering, Çukurova University, Adana, Turkey  
<sup>\*</sup> Corresponding author: shaheengeolo@gmail.com

</div>

---

## 📌 Overview

**Marmara-Fusion** is the first physics-guided, self-supervised multimodal AI framework for seismic gap state estimation on the Main Marmara Fault (MMF). It fuses **five geophysical data streams** — fault geometry, geodetic coupling, seismicity, thermal state, and basin structure — through attention-weighted fusion and a physics-constrained autoencoder to produce physically interpretable hazard scores for each fault segment.

The MMF beneath Istanbul represents one of the most critical seismic hazards in the world: an M≥7 earthquake is overdue following **~260 years** of elastic strain accumulation since the last major rupture in 1766 AD.

<div align="center">
<img src="Figures/Fig01_Marmara_Tectonic_Map.png" width="90%" alt="Marmara Tectonic Map">

*Figure 1. Main Marmara Fault system: six fault segments, historical seismicity (400 AD–2025), and the ~150 km Istanbul seismic gap.*
</div>

---

## 🔬 Key Results

| Metric | Marmara-Fusion | Best Baseline (Gradient Boosting) | Improvement |
|--------|:--------------:|:---------------------------------:|:-----------:|
| **R²** | **0.948** | 0.810 | +13.8% |
| **MAE** | **0.429** | 0.848 | −49.4% |
| **RMSE** | **0.617** | 0.921 | −33.0% |

### Critical Segment Identification

| Segment | Hazard Score | Coupling χ | 30-yr Rupture Probability | Classification |
|---------|:----------:|:----------:|:------------------------:|:--------------:|
| **Kumburgaz** | **9.8** | 1.00 | **81%** | CASCADE_HIGH |
| **Çınarcık** | **9.5** | 0.97 | **78%** | CASCADE_HIGH |
| Central High | 7.0 | 0.53 | 62% | CASCADE_HIGH |
| Central Basin | 5.5 | 0.22 | 35% | CREEP_BUFFER |
| Tekirdağ | 5.0 | 0.43 | 12% | INTERACTING |
| Western High | 4.5 | 0.30 | 45% | CREEP_BUFFER |

### Ablation Study — Physics Constraints Are the Largest Single Contributor

| Configuration | R² | ΔR² |
|---------------|:--:|:---:|
| Full Marmara-Fusion | 0.948 | — |
| w/o Physics Constraints | 0.812 | **−0.136** |
| w/o Attention Fusion | 0.791 | −0.157 |
| w/o Thermal Modality | 0.853 | −0.095 |
| w/o Geodetic Modality | 0.821 | −0.127 |
| Single Modality (Geodetic only) | 0.634 | −0.314 |

---

## 🏗️ Architecture

Marmara-Fusion comprises three sequential stages:

1. **Stage 1 — Self-Supervised Contrastive Pre-training**: SimSiam-style augmentation applied independently to each of the five geophysical modalities, using published measurement uncertainties (σ = 10–20%) as domain-aware noise.

2. **Stage 2 — Multimodal Attention Fusion**: Gradient-free optimization learns differential modality weights. Converged weights: *Geodetic (0.26) > Seismicity (0.22) > Thermal (0.19) > Geometry (0.18) > Basin (0.15)*.

3. **Stage 3 — Physics-Guided Autoencoder**: Compresses the 25-dimensional fused representation into an 8-dimensional latent space with three physics penalty terms: Coulomb failure (Stein et al., 1997), thermal weakening (Bürgmann & Dresen, 2008), and BPT recurrence (Matthews et al., 2002).

<div align="center">
<img src="Figures/Fig02_Architecture_Diagram.png" width="85%" alt="Marmara-Fusion Architecture">

*Figure 2. Three-stage Marmara-Fusion architecture: contrastive pre-training → attention-weighted fusion → physics-constrained autoencoder.*
</div>

---

## 📁 Repository Structure

```
Marmara-Fusion/
│
├── README.md                          ← You are here
├── LICENSE                            ← MIT License
├── CITATION.cff                       ← Citation metadata
├── requirements.txt                   ← Python dependencies
├── .gitignore
│
├── 01_data_loader.py                  ← Data ingestion & multimodal tensor builder
├── 02_marmara_fusion_model.py         ← Model architecture & benchmark comparison
├── 03_visualizations.py               ← All 12 publication figures
│
├── Data/
│   ├── DATA_DESCRIPTION.md            ← Full data documentation
│   ├── Marmara_Sea_Geophysical_Geological_Database.xlsx
│   │       10 thematic sheets, 50 DOI-verified references
│   │
│   ├── Marmara_Faults_GeoParams_VERIFIED/
│   │       Marmara_Faults_GeoParams.shp  (+.dbf .shx .prj .cpg)
│   │       421 fault traces, 30 attributes, EPSG:32633
│   │
│   └── Marmara_SubBasins_edges_aligned_with_attributes/
│           Marmara_SubBasins_edges_aligned_with_attributes.shp  (+sidecars)
│           6 sub-basin polygons
│
├── Figures/                           ← Generated publication figures (12 PNGs)
│
└── Paper/
    └── Marmara_Fusion_Paper.docx      ← Full manuscript
```

---

## ⚙️ Installation

### Prerequisites

- Python ≥ 3.9
- pip or conda

### Setup

```bash
# Clone the repository
git clone https://github.com/shaheengeolo/Marmara-Fusion.git
cd Marmara-Fusion

# Install dependencies
pip install -r requirements.txt

# If geopandas installation fails on Windows, use conda instead:
# conda install -c conda-forge geopandas
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical computation |
| `pandas` | Tabular data handling |
| `geopandas` | Geospatial shapefile I/O |
| `scikit-learn` | ML baselines, preprocessing, cross-validation |
| `scipy` | Statistical tests |
| `matplotlib` | Publication figure generation |
| `openpyxl` | Excel (.xlsx) reader backend |
| `xgboost` | *Optional* — XGBoost benchmark model |
| `lightgbm` | *Optional* — LightGBM benchmark model |

---

## 🚀 Usage

### Quick Start (Jupyter Notebook)

```python
# Cell 1 — Load data
%run 01_data_loader.py

# Cell 2 — Train model & run benchmarks
%run 02_marmara_fusion_model.py

# Cell 3 — Generate all 12 publication figures
%matplotlib inline          # to also display figures in the notebook
%run 03_visualizations.py
```

### Command Line

```bash
python 01_data_loader.py            # Loads data, prints summary
python 02_marmara_fusion_model.py   # Trains Marmara-Fusion + 7 benchmarks
python 03_visualizations.py         # Generates 12 figures → Figures/
```

### Configuration

All file paths live in a single CONFIG block at the top of `01_data_loader.py`:

```python
DATA_DIR   = r"C:\Users\shahe\Desktop\manuscipts for publication\Marmara Self learning multimodal\Data"
OUTPUT_DIR = r"C:\Users\shahe\Desktop\manuscipts for publication\Marmara Self learning multimodal\Figures"
```

To run on Linux/macOS or a different folder, edit **only** these two lines.

---

## 📊 Data Description

The Marmara Geophysical Database comprises three verified input files:

### 1. Fault Segment Shapefile (421 traces)

| Attribute | Description | Unit |
|-----------|-------------|------|
| `STRIKE` | Fault strike azimuth | degrees |
| `DIP` | Fault dip angle | degrees |
| `RAKE` | Slip vector rake | degrees |
| `SLIP_RT` | Interseismic slip rate | mm/yr |
| `SLIP_DEF` | Accumulated slip deficit | mm |
| `COUPLING` | Interseismic coupling ratio χ | dimensionless [0–1] |
| `LOCK_DEP` | Locking depth | km |
| `CREEP_RT` | Aseismic creep rate | mm/yr |
| `CHAR_MW` | Characteristic magnitude | Mw |
| `HF_MWM2` | Surface heat flow | mW/m² |
| `HAZ_SCOR` | Composite hazard score | [0–10] |
| `COUL_MP` | Coulomb stress perturbation | MPa |

### 2. Excel Database (10 sheets, 50 DOI-verified references)

| Sheet | Records | Key Contents |
|-------|:-------:|--------------|
| `Fault_Segments` | 18 | Segment-level kinematics and coupling |
| `Historical_Earthquake` | 54 | Major earthquakes 400 AD – 2025 |
| `Crustal_Structure` | 24 | Moho depth, Vp, sediment thickness |
| `GPS_Geodetic` | 13 | Slip rate, coupling, accumulated deficit |
| `Heat_Flow_Thermal` | 16 | Heat flow, thermal conductivity, Curie depth |
| `Seismicity_Parameters` | 68 | b-value, seismicity rate, focal mechanisms |
| `Basin_Morphotectonics` | 9 | Basin type, dimensions, subsidence rate |
| `EWS_Parameters` | 27 | Early warning alert thresholds |
| `Regional_Tectonics` | 29 | NAF kinematics, Anatolia velocity field |
| `Verified_References` | 50 | DOI-verified, CrossRef-validated sources |

### 3. Sub-Basin Shapefile (6 polygons)

Six pull-apart basins and bathymetric highs along the MMF corridor, with area, depth, and subsidence attributes.

> **All raw observations are derived from previously published, DOI-verified sources.** No new primary field data were collected. See the `Verified_References` sheet for the complete source list.

---

## 📈 Figures

All 12 publication-quality figures are generated by `03_visualizations.py`:

| Figure | Title | Description |
|:------:|-------|-------------|
| 1 | Tectonic Map | MMF segments, historical seismicity (400 AD–2025), seismic gap annotation |
| 2 | Architecture Diagram | Three-stage Marmara-Fusion architecture flowchart |
| 3 | Radar Charts | Per-segment multimodal profiles across 5 geophysical axes |
| 4 | Coupling & Deficit | Coupling ratio, slip deficit, and hazard score bar panels |
| 5 | Historical Seismicity | 2,000-year timeline + space-time migration diagram |
| 6 | Attention & Importance | Learned modality weights + physics feature importances |
| 7 | Model Comparison | 8-model benchmark (MAE and R²) |
| 8 | Physics Validation | Elastic loading, thermal control, moment deficit, Coulomb stress |
| 9 | Latent Space | PCA projection of autoencoder latent representations |
| 10 | Thermal & Crustal | Heat flow map, Moho profile, Vp structure, Curie depth |
| 11 | EWS Parameters | Early warning integration framework and risk matrix |
| 12 | Summary Results | Predicted vs. observed, ablation, ranking, 30-yr probabilities |

---

## 📜 Code Description

### `01_data_loader.py` — Data Ingestion and Multimodal Tensor Builder

Loads all three input files (fault shapefile, basin shapefile, Excel database), aggregates 421 fault traces into 6 major segments, computes physics-derived features (elastic strain energy, moment deficit, thermal index, BPT probability), and constructs five normalized modality tensors (Geometry, Geodetic, Seismicity, Thermal, Basin) each of shape `(6, 5)`.

**Key functions:**

| Function | Description |
|----------|-------------|
| `load_all_data()` | Reads shapefiles and all 9 Excel sheets |
| `build_segment_feature_matrix()` | Aggregates 421 traces → 6 segments with 18+ features |
| `prepare_multimodal_tensors()` | Builds 5 modality tensors (StandardScaler-normalized) |
| `get_segment_labels_and_metadata()` | Assigns CASCADE_HIGH / CREEP_BUFFER / INTERACTING labels |

### `02_marmara_fusion_model.py` — Model Architecture and Benchmarks

Implements the complete Marmara-Fusion framework and runs Leave-One-Out cross-validation against seven baseline models.

**Key components:**

| Component | Description |
|-----------|-------------|
| `ContrastivePhysicsEncoder` | SimSiam-style self-supervised pre-training per modality |
| `PhysicsGuidedAutoencoder` | Autoencoder with Coulomb, thermal, and BPT loss penalties |
| `MultimodalAttentionFusion` | Gradient-free attention weight optimization over 200 samplings |
| `MarmaraFusion` | End-to-end wrapper combining all three stages |
| `run_benchmark_models()` | LOO-CV comparison: Ridge, SVR, MLP, RF, GB, XGBoost, LightGBM |
| `compute_physics_features()` | 9 physics-derived scalar features with permutation importances |

**Physics functions:**

| Function | Equation |
|----------|----------|
| `coulomb_failure_function()` | CFF = τ − μ′σ_n |
| `elastic_slip_deficit()` | Δu = V · T · χ |
| `seismic_moment_deficit()` | M₀ = μ · A · Δu |
| `brune_stress_drop()` | Δσ = (7/16) · M₀ / r³ |

### `03_visualizations.py` — Publication Figure Generator

Generates all 12 publication-quality figures with energetic color schemes, bold fonts, dark backgrounds, and proper annotations. Includes the improved Figure 1 with leader-line earthquake labels and segment name callouts connected by arrows.

**Output:** 12 PNG files at 150–160 DPI saved to the configured `OUTPUT_DIR` (default: `Figures/`).

---

## 🔖 Citation

If you use Marmara-Fusion in your research, please cite:

```bibtex
cff-version: 1.2.0
message: "If you use this repository, please cite it as below."
title: "Marmara-Fusion: A Physics-Guided Self-Supervised Multimodal AI Framework for Seismic Gap State Estimation Along the Main Marmara Fault"
authors:
  - family-names: "Saleh Ahmed"
    given-names: "Shaheen Mohammed"
  - family-names: "Güneyli"
    given-names: "Hakan"
  - family-names: "Karakilcik"
    given-names: "Hatice"
year: 2025
version: "v1.0.0"
doi: "10.5281/zenodo.20450192"
url: "https://github.com/shaheengeolo/Marmara-Multimodal-Seismic-AI"
repository-code: "https://github.com/shaheengeolo/Marmara-Multimodal-Seismic-AI"
```

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

We thank **JAMSTEC** for ocean-bottom seismograph data access, **KOERI** (Kandilli Observatory and Earthquake Research Institute) for seismicity catalog access, and **GFZ Potsdam** for GONAF monitoring data and technical documentation. Historical earthquake data were sourced from Ambraseys (2002) and Soysal et al. (1981).

---

<div align="center">

**⚠️ The Kumburgaz–Çınarcık corridor beneath Istanbul has not ruptured in 260 years.**  
**Continuous multimodal monitoring is essential.**

</div>
