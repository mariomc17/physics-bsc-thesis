# Physics B.Sc. Thesis — Conditional Diffusion for Spiral Galaxies

Codebase for my B.Sc. Thesis in Physics at the University of Alicante (**9.0/10**): end-to-end preprocessing pipeline on **SDSS DR16** spiral galaxies and a physics-conditioned pixel-space U-Net diffusion model trained on **NVIDIA A100** GPUs.

## Pipeline Structure

- **`RECOLECCION DE DATOS/` — Data Extraction**
  - 5-table SQL query on SDSS DR16 (~30,000 face-on spiral galaxies, `p_cs_debiased > 0.90`, `p_edge < 0.10`).
  - Multithreaded 512×512 RGB cutout downloader with rate limiting.
- **`DATA CLEANING/` — Artifact Filtering & Sky Background**
  - Removed **1,578** corrupted images: 229 chromatic aberrations (Green Ratio $RV < 0.48$) + 1,349 blooming/cosmic-ray/line artifacts (OpenCV HSV, Canny, Probabilistic Hough Transform).
  - Sky background estimated over 24 perimeter patches with Tukey IQR outlier rejection.
- **`SEGMENTACION MORFOLOGICA/` — Morphological Segmentation**
  - Compared 3 methods (bounding box, `photutils` connected components, and 2nd-order moment / inertia-tensor elliptical fit); selected elliptical segmentation with per-channel background homogenization.
- **`ANALISIS DE DATOS/` & `EMPAQUETADO DE DATOS/` — Feature Selection & HDF5**
  - Pearson correlation (1st–99th percentile truncation) and distribution analysis to select a 4D conditioning vector: pixel scale (`Astropy` cosmology), stellar mass, stellar age, and Petrosian radius.
  - Serialized ~27,000 clean galaxies (20k train / 7k test) with propagated uncertainties to **HDF5**.
- **`CLUSTER DGX/` — Conditional Diffusion Model**
  - U-Net diffusion model (**PyTorch**, **Diffusers**) with `GroupNorm`, `SiLU`, **AdaGN-Zero**, FlashAttention self-attention (16×16, 8×8), `v-prediction`, Min-SNR weighting ($\gamma = 5$), Classifier-Free Guidance (15% drop), EMA, and stochastic $\mathcal{N}(\mu, \sigma^2)$ uncertainty augmentation.
  - Containerized in **Docker** (`pytorch:2.2.0-cuda12.1-cudnn8-runtime`) for NVIDIA A100 training; synthetic galaxy generation via **DDIM** sampling.

<!-- Optional: add 1-2 thesis figures inside assets/ and uncomment below -->
<!-- ![Generated spiral galaxies](assets/generated_gallery.png) -->

## Tech Stack

`Python` · `PyTorch` · `Diffusers` · `SQL` · `OpenCV` · `NumPy` · `SciPy` · `Pandas` · `Astropy` · `Photutils` · `HDF5` · `Matplotlib` · `Seaborn` · `Docker`
