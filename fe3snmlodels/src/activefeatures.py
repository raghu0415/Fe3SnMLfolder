import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "compiled_mbe_data.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "active_learning_data.csv"


def build_active_features():
    print("Loading compiled data for Active Learning...")
    if not INPUT_FILE.exists():
        print(f"Error: Could not find {INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE)

    # =================================================================
    # 1. IMPUTATION
    # =================================================================
    missing_eds = df["eds"].isnull().any()
    missing_xrd = "xrd" in df.columns and df["xrd"].isnull().any()

    if missing_eds or missing_xrd:
        base_cols = [
            "filamentpower",
            "cfwhm",
            "lfwhm",
            "rfwhm",
            "mean_width",
            "curve_variance",
        ]
        if "flux_ratio" in df.columns:
            base_cols.insert(0, "flux_ratio")
        elif "growthtime" in df.columns:
            base_cols.insert(0, "growthtime")

        impute_cols = base_cols + ["eds"]
        if "xrd" in df.columns:
            impute_cols.append("xrd")

        imputer = IterativeImputer(
            estimator=BayesianRidge(), max_iter=20, random_state=42
        )
        df_imputed = pd.DataFrame(
            imputer.fit_transform(df[impute_cols]), columns=impute_cols
        )

        if missing_eds:
            df["eds"] = df_imputed["eds"]
        if missing_xrd:
            df["xrd"] = df_imputed["xrd"]

    # =================================================================
    # 2. NORMALIZATION (Scale 0 to 1 for Physics Calculations)
    # =================================================================
    scaler = MinMaxScaler()
    phys_cols = [
        "cfwhm",
        "lfwhm",
        "rfwhm",
        "mean_width",
        "curve_variance",
        "subcfwhm",
        "sublfwhm",
        "subrfwhm",
        "submean_width",
        "subcurve_variance",
    ]

    actual_phys_cols = [c for c in phys_cols if c in df.columns]
    df_s = pd.DataFrame(
        scaler.fit_transform(df[actual_phys_cols]), columns=actual_phys_cols
    )

    # Save the Substrate Master Score as an ML input feature
    # USING THE CORRECTED 40/20/20/20 PHYSICS WEIGHTS
    # USING THE CORRECTED 40/20/20/20 PHYSICS WEIGHTS
    if all(c in df_s.columns for c in ["sublfwhm", "subrfwhm", "subcfwhm", "submean_width", "subcurve_variance"]):
        sub_penalty = (
            ((df_s["sublfwhm"] + df_s["subrfwhm"]) / 2 * 0.40)  
            + (df_s["submean_width"] * 0.20)  
            + (df_s["subcfwhm"] * 0.20)  
            + (df_s["subcurve_variance"] * 0.20)  
        )
        # Convert penalty to a 0-100 SCORE (Higher is better)
        df["Sub_RHEED_Master"] = (1.0 - sub_penalty) * 100
        # Prevent 0-drops on missing data by using the median
        df["Sub_RHEED_Master"].fillna(df["Sub_RHEED_Master"].median(), inplace=True)
    else:
        df["Sub_RHEED_Master"] = 50.0  # Fallback to an "average" 50/100

    # =================================================================
    # 3. ROBUST ADDITIVE SCORING
    # =================================================================

    # --- A. RHEED Morphology Score (0 to 100) ---
    side_fwhm = (df_s["lfwhm"] + df_s["rfwhm"]) / 2
    rheed_penalty = (
        (side_fwhm * 0.40)  # Edge sensitivity to roughening
        + (df_s["mean_width"] * 0.20)  # Global streak stability
        + (df_s["cfwhm"] * 0.20)  # Central out-of-plane order
        + (df_s["curve_variance"] * 0.20)  # Structural strain/mosaicity
    )
    score_rheed = (1.0 - rheed_penalty) * 100

    # --- B. EDS Chemistry Score (0 to 100) ---
    score_eds = np.exp(-((df["eds"] - 3.0) ** 2) / (2 * 0.5**2)) * 100

    # --- C. XRD Bulk Score (0 to 100) ---
    if "xrd" in df.columns:
        score_xrd = np.exp(-((df["xrd"]) ** 2) / (2 * 1.5**2)) * 100
    else:
        score_xrd = 100.0  # Default to perfect if not measured

    # =================================================================
    # 4. THE FINAL COMPOSITE SCORE (Holistic Physics)
    # =================================================================
    # Weights: RHEED (50%), EDS (25%), XRD (25%)
    df["Score_Holistic"] = (
        (score_rheed * 0.50) + (score_eds * 0.25) + (score_xrd * 0.25)
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(
        f"Success! Data with Robust Additive Holistic Score saved to: {OUTPUT_FILE.name}"
    )


if __name__ == "__main__":
    build_active_features()
