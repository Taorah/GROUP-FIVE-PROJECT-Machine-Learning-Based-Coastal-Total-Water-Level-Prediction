# Machine Learning-Based Prediction of Coastal Total Water Levels Using CNN-LSTM

This repository contains Python code for predicting coastal Total Water Levels (TWL) using a Convolutional Neural Network–Long Short-Term Memory (CNN-LSTM) model and a bagged regression tree ensemble. The workflow combines NOAA tidal predictions and ADCIRC-derived non-tidal residuals (NTR) to learn corrections to linear superposition in hydraulically constrained estuaries. Panama City, Florida, is used as the case study.

---

## 📘 Features of This Repository

- Loads and synchronizes hourly NOAA and ADCIRC datasets.
- Computes the residual between observed TWL and linear superposition.
- Trains a bagged tree ensemble using current and lagged tide and NTR inputs.
- Trains CNN-LSTM models using 24-, 48-, and 72-hour input windows and learning rates of 0.001 and 0.003.
- Evaluates overall model performance and two selected extreme flooding events.

---

## 📁 Repository Contents

```text
├── run_ml.py            # Main Python script containing the full workflow
├── README.md            # Documentation
├── requirements.txt     # Python dependencies
├── noaa_*.csv           # NOAA water-level and tidal prediction dataset
└── Panama_City_*.csv    # ADCIRC non-tidal residual dataset
```

---

## 🧠 How the Model Works

### 1. Linear Prediction

`TWL_linear = tide + NTR`

### 2. Bagged Regression Tree Ensemble

The model uses 200 bootstrap-sampled regression trees and current, one-hour and three-hour lagged inputs to predict the residual:

`residual = TWL_observed - TWL_linear`

### 3. CNN-LSTM Prediction

- Input: tide and NTR from the previous 24, 48 or 72 hours.
- Architecture: 1D convolution, ReLU, LSTM (120 hidden units), dropout and fully connected layers.
- Output: residual at the next time step.
- Training: Adam optimizer, mean squared error loss, 15 epochs.

The predicted residual is added to the linear estimate to reconstruct TWL. The residual can contain nonlinear effects and errors in the numerical estimates.

---

## 🔧 Requirements

- Python 3.9–3.11
- NumPy, pandas, Matplotlib, scikit-learn, joblib and PyTorch (see `requirements.txt`).
- CPU or CUDA-enabled GPU (recommended for CNN-LSTM training).

---

## 📥 Input Data

Both CSV files are provided in the repository. Keep them in the same directory as `run_ml.py`.

| Dataset | Required columns |
| --- | --- |
| NOAA Station 8729108, Panama City | `time`, `TWL`, `tide` |
| ADCIRC Station 303, Panama City | `Datetime`, `NTR` |

NOAA TWL and predicted tide are in meters relative to mean sea level (MSL). ADCIRC NTR (meters) is derived from tide-plus-meteorology minus tide-only simulations using ERA5 wind and atmospheric pressure forcing. Time stamps are treated as hourly and aligned on a common time convention.

Training: 1990–2015. Testing: 2016 through January 1, 2020, 00:00 (the end of the ADCIRC record). Missing records are not bridged when constructing input sequences.

---

## 🚀 How to Run

1. Download or clone this repository and open a terminal in the repository folder.
2. Install the required Python packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

   For GPU execution, install the appropriate CUDA-enabled PyTorch build for your system using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

3. Run the script:

   ```bash
   python run_ml.py
   ```

   The script automatically uses a CUDA GPU when available, otherwise it uses the CPU. To require a GPU:

   ```bash
   python run_ml.py --require-gpu
   ```

   For a quick workflow check (reduced training, not scientific results):

   ```bash
   python run_ml.py --smoke
   ```

   If the datasets are stored elsewhere, use `--data-dir` followed by the folder path.

---

## 📊 Outputs

Running the script generates performance metrics (RMSE, correlation and MAE), time-series and scatter plots, extreme-event comparisons, training runtimes and trained models in the `results/` folder. Smoke tests write to `results_smoke/`. No precomputed outputs are included in this repository.

---
## Contributors

This project was developed by Group Five as part of the CSC733/733E: Machine Learning course.

- Taofiq D. Yusuf
- Oyetayo T. Oyewo
- Lawrence N. Udoh
- Kevin B. Bigting
- Subhrajyoti S. Kundu
- Fiyinfoluwa E. Abisoye

## DataSet References
## Tide and Obsrved TOTAL WATER LEVEL
National Oceanic and Atmospheric Administration. (2006). Water levels: Panama City Beach, FL (Station 8729210). Tides & Currents. Retrieved November 8, 2026, from https://tidesandcurrents.noaa.gov/waterlevels.html?id=8729210 
## ADCIRC FORCINGS FOR NTR WATER LEVEL
Yusuf, T., Bacopoulos, P., and Brand, M. (2026). MET2MOD: A workflow for downloading ERA5 meteorological forcing and generating Oceanweather (OWI) forcing files for coastal models. GitHub repository: _https://github.com/Taorah/MET2MOD .


