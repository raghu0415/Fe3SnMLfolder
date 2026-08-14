# Active Learning & Modeling Pipeline Documentation

This document provides technical documentation for the feature engineering pipeline, active learning loops, diagnostic tools, and publication figure generators across the repository.

---

## 1. Data Preprocessing & Feature Engineering

### `activefeatures.py`
* **Type:** Data Preprocessing & Feature Engineering Pipeline
* **Primary Objective:** Transforms compiled raw growth data (`compiled_mbe_data.csv`) into the finalized `active_learning_data.csv` dataset by imputing missing experimental metrics, calculating substrate quality, and constructing the composite target variable (`Score_Holistic`).
* **Core Logic:**
  * **Iterative Imputation:** Uses `IterativeImputer` backed by a `BayesianRidge` regressor to impute missing chemical stoichiometry (`eds`) and bulk crystalline data (`xrd`) based on physical growth parameter correlations.
  * **Substrate Quality Metric (`Sub_RHEED_Master`):** Scales substrate RHEED parameters with `MinMaxScaler` and applies a physics-based penalty weighting (40% side FWHM, 20% mean width, 20% central FWHM, 20% curve variance) to output a normalized substrate score ($0 \text{ to } 100$).
  * **Holistic Scoring Engine (`Score_Holistic`):** Computes a composite target score ($0 \text{ to } 100$) combining:
    * **RHEED Surface Morphology (50% Weight):** Evaluates film surface quality using the 40/20/20/20 penalty weighting.
    * **EDS Stoichiometry (25% Weight):** Evaluates chemical composition via a Gaussian function centered at 3.0 ($\sigma = 0.5$).
    * **XRD Bulk Crystallinity (25% Weight):** Evaluates bulk structural alignment via a Gaussian function centered at 0.0 ($\sigma = 1.5$).
  * **Output Pipeline:** Saves the processed dataset directly to `data/processed/active_learning_data.csv` for downstream consumption.

---

## 2. Active Learning Loops (`activeloopei*.py`)

### `activeloopei2.py`
* **Type:** Console-Based Active Learning Loop
* **Primary Objective:** Initial text-driven active learning recommendations.
* **Core Logic:**
  * Fits a Random Forest surrogate regressor on historical material growth features (`flux_ratio`, `filamentpower`, `Sub_RHEED_Master`).
  * Utilizes an Upper Confidence Bound (UCB) strategy to navigate chamber parameter boundaries.
  * Outputs textual recommendations directly to the console, distinguishing between a **Global Explorer** (sampling high-uncertainty regions) and a **Local Safe Exploiter** (sampling near high-scoring historical growths).

### `activeloopei3.py`
* **Type:** Comparative Algorithm Defense & Model Failure Mode Analysis
* **Primary Objective:** Algorithmic justification for selecting Random Forest over competing surrogate models.
* **Core Logic:**
  * Compares **Random Forest (RF)** against **Gaussian Process Regression (GPR)**, **Bayesian Ridge**, and **XGBoost**.
  * Generates 1D slice/trajectory plots across physical parameter space to highlight distinct failure modes in non-RF models:
    * **GPR:** Demonstrates kernel variance collapse outside dense data regions.
    * **Bayesian Ridge:** Illustrates how linear constraints fail to capture non-linear physical optima ("Goldilocks zones").
    * **XGBoost:** Visualizes over-fitting to noisy experimental growth points.

### `activeloopei4.py`
* **Type:** Active Learning Diagnostics Hub & Validation Engine
* **Primary Objective:** Candidate experiment generation paired with surrogate model validation plots.
* **Core Logic:**
  * Employs **Expected Improvement (EI)** as the acquisition function derived from Random Forest ensemble uncertainty.
  * **Parity Plot Generation:** Produces a LOOCV Predicted vs. Actual score parity plot to evaluate overall fit quality and identify residual outliers.
  * **Feature Importance Plot Generation:** Computes and plots relative feature importances (Gini importance) to display the influence of physical parameters (`flux_ratio`, `filamentpower`, `Sub_RHEED_Master`) on growth quality.
  * Tracks historical growth trajectories and evolution metrics across sequential experimental iterations.

---

## 3. Optimization Landscapes & Publication Plots

### `fig2.py`
* **Type:** Parameter Optimization Landscape Plotter (Panel C)
* **Primary Objective:** Visualizing the 2D Expected Improvement ($EI$) acquisition surface.
* **Core Logic:**
  * Constructs a dense 2D parameter grid over **Flux Ratio (Fe/Sn)** and **Filament Power (W)**.
  * Trains a Random Forest ensemble to extract prediction mean ($\mu$) and ensemble standard deviation ($\sigma$) across grid points.
  * Calculates Expected Improvement ($EI$) and applies Gaussian filtering (`gaussian_filter`) to yield a smooth, continuous surface map.
  * Uses `pcolormesh` with a custom `PRX_BuRd` colormap to render the acquisition landscape.
  * Plots historical growth coordinates at their exact positions without jitter ($\circ$) and highlights the global Expected Improvement maximum as the proposed target star ($\star$).

### `inset.py`
* **Type:** Validation Parity Plot with Error Inset
* **Primary Objective:** Evaluating Random Forest performance with detailed tracking for recent experimental runs.
* **Core Logic:**
  * Performs Leave-One-Out Cross-Validation (LOOCV) using `RandomForestRegressor`.
  * Renders a primary Parity Plot (LOOCV Predicted Score vs. Actual Score) with a $\pm 10$ error margin band.
  * **Key Visualization Feature:** Embeds an **inset line graph** in the bottom-right corner detailing the exact absolute prediction error for the latest 4 growths (Runs 18–21).
  * Also generates feature importance (Gini) bar charts and model MAE benchmark comparisons.

### `knn.py`
* **Type:** K-Nearest Neighbors Surrogate & Diagnostics
* **Primary Objective:** Hyperparameter tuning and validation for KNN regression.
* **Core Logic:**
  * Enforces `StandardScaler` transformations, which are strictly required for Euclidean distance calculations in physical feature space.
  * Executes LOOCV across neighbor counts $k \in [1, 14]$ to find the optimal $k$ value that minimizes MAE.
  * Generates a 3-panel diagnostic plot:
    1. **Hyperparameter Curve:** LOOCV MAE vs. Number of Neighbors ($k$).
    2. **Validation Parity Plot:** Predicted vs. Actual scores at optimal $k$.
    3. **Residual Distribution:** Prediction residuals (Actual $-$ Predicted) across score ranges.

### `kmeans.py`
* **Type:** Recent Growth Error & Prediction Tracking
* **Primary Objective:** Detailed performance tracking focusing specifically on the latest experimental iterations.
* **Core Logic:**
  * Isolates the latest 4 experimental growths (Runs 18, 19, 20, 21) from LOOCV evaluation.
  * **Bar Chart Plot:** Displays the absolute prediction error per growth run.
  * **Tracking Plot:** Visualizes chronological progression by overlaying Actual Holistic Scores against LOOCV Predicted Scores, highlighting error gaps with shaded regions.