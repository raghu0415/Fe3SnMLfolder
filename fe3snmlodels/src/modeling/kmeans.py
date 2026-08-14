import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from pathlib import Path

# --- 1. DIRECTORY & DATA SETUP ---
try:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
except NameError:
    PROJECT_ROOT = Path.cwd()

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "active_learning_data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Save paths for the two new SVGs
SAVE_PATH_ABS_ERROR = REPORTS_DIR / "fig_latest_runs_absolute_error.svg"
SAVE_PATH_PREDICTIONS = REPORTS_DIR / "fig_latest_runs_predictions.svg"

# --- 2. LOAD & PREP REAL DATA ONLY ---
# STRICT ENFORCEMENT: No dummy data allowed.
if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"❌ CRITICAL ERROR: Real data file not found at {DATA_FILE}. "
        "As strictly requested, dummy data generation is disabled. Please ensure your dataset is in the correct path."
    )

df = pd.read_csv(DATA_FILE)
df_filled = df.copy()
features = ["flux_ratio", "filamentpower", "Sub_RHEED_Master"]
for col in features + ["Score_Holistic"]:
    if col in df_filled.columns:
        df_filled[col] = df_filled[col].fillna(df_filled[col].mean())

X = df_filled[["flux_ratio", "filamentpower", "Sub_RHEED_Master"]].values
y = df_filled["Score_Holistic"].values

# Standardize features
X_scaled = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

# --- 3. RANDOM FOREST (LOOCV PREDICTIONS) ---
rf = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
loo = LeaveOneOut()
y_pred_cv = np.zeros_like(y)

for train_index, test_index in loo.split(X_scaled):
    X_train, X_test = X_scaled[train_index], X_scaled[test_index]
    y_train = y[train_index]
    rf.fit(X_train, y_train)
    y_pred_cv[test_index] = rf.predict(X_test)

# --- 4. EXTRACT LATEST 4 GROWTHS (Runs 18, 19, 20, 21) ---
latest_runs_indices = range(len(y) - 4, len(y))  # Last 4 indices
run_numbers = [
    i + 1 for i in latest_runs_indices
]  # 1-indexed run numbers (e.g., 18, 19, 20, 21)

y_latest = y[-4:]
y_pred_latest = y_pred_cv[-4:]
absolute_errors = np.abs(y_latest - y_pred_latest)

# --- 5. PRX PUBLICATION STYLING & PLOTTING ---
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["font.size"] = 11

# ==========================================================
# === PLOT 1: Absolute Error vs Growth Number ===
# ==========================================================
fig1, ax1 = plt.subplots(figsize=(6, 4.5))

# Brighter Crimson Red for errors
bars = ax1.bar(
    run_numbers,
    absolute_errors,
    color="#D32F2F",
    width=0.5,
    alpha=0.9,
    edgecolor="#1E293B",
    linewidth=1.5,
)

ax1.set_xlabel("Growth Number (Run)", fontweight="bold", labelpad=10)
ax1.set_ylabel("Absolute Prediction Error", fontweight="bold", labelpad=10)
ax1.set_title("LOOCV Absolute Error (Latest 4 Growths)", fontweight="bold", pad=12)

# Formatting
ax1.set_xticks(run_numbers)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.yaxis.grid(True, linestyle="--", alpha=0.6, color="#CBD5E1")
ax1.set_axisbelow(True)

# Annotate exact error values on top of bars
for bar in bars:
    height = bar.get_height()
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.5,
        f"{height:.1f}",
        ha="center",
        va="bottom",
        fontweight="bold",
        color="#1E293B",
        fontsize=10,
    )
ax1.set_ylim(0, max(absolute_errors) + (max(absolute_errors) * 0.2))

fig1.tight_layout()
fig1.savefig(
    SAVE_PATH_ABS_ERROR, format="svg", transparent=True, bbox_inches="tight", dpi=600
)
print(f"✅ Absolute Error Plot saved to: {SAVE_PATH_ABS_ERROR}")

# ==========================================================
# === PLOT 2: Predicted & Actual Scores vs Growth Number ===
# ==========================================================
fig2, ax2 = plt.subplots(figsize=(6, 4.5))

# Plot Actual Scores (Brighter Azure Blue)
ax2.plot(
    run_numbers,
    y_latest,
    color="#2878C7",
    marker="o",
    markersize=9,
    linewidth=2.5,
    label="Actual Holistic Score",
    zorder=3,
    markeredgecolor="white",
)

# Plot Predicted Scores (Luminous Gold Stars)
ax2.plot(
    run_numbers,
    y_pred_latest,
    color="#FFD700",
    marker="*",
    markersize=14,
    linewidth=2.5,
    linestyle="--",
    label="LOOCV Predicted Score",
    zorder=4,
    markeredgecolor="black",
)

# Shaded area between predictions and reality to visually highlight the error
ax2.fill_between(
    run_numbers, y_latest, y_pred_latest, color="#CBD5E1", alpha=0.3, zorder=1
)

ax2.set_xlabel("Growth Number (Run)", fontweight="bold", labelpad=10)
ax2.set_ylabel("Holistic Quality Score", fontweight="bold", labelpad=10)
ax2.set_title("Model Prediction Tracking (Latest 4 Growths)", fontweight="bold", pad=12)

# Formatting
ax2.set_xticks(run_numbers)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.yaxis.grid(True, linestyle=":", alpha=0.6, color="#94A3B8")
ax2.set_axisbelow(True)

# Ensure y-axis covers the spread nicely
y_min = min(min(y_latest), min(y_pred_latest))
y_max = max(max(y_latest), max(y_pred_latest))
ax2.set_ylim(y_min - 10, y_max + 15)

ax2.legend(loc="upper left", fontsize=10, framealpha=0.9, edgecolor="#CBD5E1")

fig2.tight_layout()
fig2.savefig(
    SAVE_PATH_PREDICTIONS, format="svg", transparent=True, bbox_inches="tight", dpi=600
)
print(f"✅ Predictions Tracking Plot saved to: {SAVE_PATH_PREDICTIONS}")

plt.show()
