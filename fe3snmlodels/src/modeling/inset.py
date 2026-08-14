import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error
from pathlib import Path

# --- 1. DIRECTORY & DATA SETUP ---
try:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
except NameError:
    PROJECT_ROOT = Path.cwd()

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "active_learning_data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Define separate save paths for the 3 SVGs
SAVE_PATH_PARITY = REPORTS_DIR / "fig_rf_parity_plot.svg"
SAVE_PATH_IMPORTANCE = REPORTS_DIR / "fig_rf_feature_importance.svg"
SAVE_PATH_COMPARISON = REPORTS_DIR / "fig_model_comparison.svg"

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

# Standardize features (Needed to give KNN a fair fight against tree models)
X_scaled = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

# --- 3. THE RANDOM FOREST (LOOCV PREDICTIONS) ---
rf = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
loo = LeaveOneOut()
y_pred_cv = np.zeros_like(y)

for train_index, test_index in loo.split(X_scaled):
    X_train, X_test = X_scaled[train_index], X_scaled[test_index]
    y_train = y[train_index]
    rf.fit(X_train, y_train)
    y_pred_cv[test_index] = rf.predict(X_test)

mae = mean_absolute_error(y, y_pred_cv)

# --- 4. FEATURE IMPORTANCES ---
rf.fit(X_scaled, y)
importances = rf.feature_importances_
feature_names = ["Flux Ratio\n(Fe/Sn)", "Filament\nPower", "Substrate RHEED\nQuality"]
indices = np.argsort(importances)
sorted_importances = importances[indices]
sorted_features = [feature_names[i] for i in indices]

# --- 5. MODEL COMPARISON (RF vs XGBoost vs KNN) ---
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=3, random_state=42
    ),
    "XGBoost": GradientBoostingRegressor(
        n_estimators=100, max_depth=3, random_state=42
    ),
    "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=3, weights="distance"),
}

mae_results = {}
for name, model in models.items():
    preds = np.zeros_like(y)
    for train_index, test_index in loo.split(X_scaled):
        model.fit(X_scaled[train_index], y[train_index])
        preds[test_index] = model.predict(X_scaled[test_index])
    mae_results[name] = mean_absolute_error(y, preds)

# Sort models by MAE for plotting (lowest error at the top)
sorted_model_names = sorted(mae_results, key=mae_results.get, reverse=True)
sorted_model_maes = [mae_results[n] for n in sorted_model_names]

# --- 6. PRX PUBLICATION STYLING & PLOTTING ---
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["font.size"] = 10

# ==========================================================
# === PLOT 1: Random Forest Validation (Parity Plot) ===
# ==========================================================
fig1, ax1 = plt.subplots(figsize=(6, 5.5))

min_val = min(y.min(), y_pred_cv.min()) - 10
max_val = max(y.max(), y_pred_cv.max()) + 10

# +- 10 Error Margin Shading (Slightly Brighter Red)
ax1.fill_between(
    [min_val, max_val],
    [min_val - 10, max_val - 10],
    [min_val + 10, max_val + 10],
    color="#D32F2F",
    alpha=0.1,
    label=r"$\pm 10$ Error Margin",
    zorder=1,
)

# Ideal Performance Line (Slightly Brighter Red)
ax1.plot(
    [min_val, max_val],
    [min_val, max_val],
    color="#D32F2F",
    linestyle="--",
    linewidth=2,
    zorder=2,
)

# Older Growths (Slightly Brighter Blue)
ax1.scatter(
    y[:-4],
    y_pred_cv[:-4],
    c="#2878C7",
    s=60,
    edgecolors="white",
    linewidth=1.0,
    alpha=0.9,
    zorder=3,
    label="Historical Data",
)

# Latest 4 Growths (Highlighted as Stars)
latest_x, latest_y = y[-4:], y_pred_cv[-4:]
ax1.scatter(
    latest_x,
    latest_y,
    c="#FFD700",
    s=180,
    marker="*",
    edgecolors="black",
    linewidth=1.0,
    zorder=4,
    label="Latest 4 Growths",
)

# Annotate Latest 4 Growths with customized offsets to prevent overlap
run_numbers = range(len(y) - 3, len(y) + 1)
custom_offsets = [
    (-15, 12),  # Run 18 (Up and Left)
    (20, 10),  # Run 19 (Up and Right)
    (-20, -15),  # Run 20 (Down and Left)
    (0, 15),  # Run 21 (Straight Up)
]

for x_val, y_val, run_idx, offset in zip(
    latest_x, latest_y, run_numbers, custom_offsets
):
    ax1.annotate(
        f"Run {run_idx}",
        (x_val, y_val),
        textcoords="offset points",
        xytext=offset,
        ha="center",
        fontsize=8,
        fontweight="bold",
        color="#1E293B",
        zorder=5,
    )

ax1.set_xlabel("Actual Holistic Score", fontweight="bold", labelpad=8)
ax1.set_ylabel("LOOCV Predicted Score", fontweight="bold", labelpad=8)
ax1.set_title("Random Forest Model Validation", fontweight="bold", pad=12)
ax1.set_xlim(min_val, max_val)
ax1.set_ylim(min_val, max_val)

metrics_text = f"N = {len(y)} Growths\nMAE = {mae:.2f}"
ax1.text(
    0.05,
    0.95,
    metrics_text,
    transform=ax1.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round,pad=0.5", facecolor="white", edgecolor="#CBD5E1", alpha=0.9
    ),
    zorder=6,
)

# Moved legend to the top left (stacked under the MAE box) and changed to 1 column to avoid overlaps
ax1.legend(
    loc="upper left",
    fontsize=8,
    framealpha=0.9,
    edgecolor="#CBD5E1",
    bbox_to_anchor=(0.05, 0.83),
    ncol=1,
)
ax1.grid(True, linestyle=":", alpha=0.6, color="#94A3B8")
ax1.set_axisbelow(True)

# ----------------------------------------------------------
# --- INSET: Absolute Error Line Graph for Latest Growths ---
# ----------------------------------------------------------
# Calculate absolute error for latest 4
abs_errors = np.abs(latest_x - latest_y)

# Create inset axes in the bottom right corner (lower and less wide than before)
ax_inset = ax1.inset_axes([0.63, 0.04, 0.33, 0.28])
ax_inset.plot(
    list(run_numbers),
    abs_errors,
    color="#D32F2F",
    marker="o",
    markersize=5,
    linewidth=2,
)

ax_inset.set_title(
    "Absolute Error per Run", fontsize=9, fontweight="bold", color="#1E293B", pad=6
)
ax_inset.set_xlabel("Run", fontsize=8, fontweight="bold", labelpad=2)
ax_inset.set_xticks(list(run_numbers))
ax_inset.tick_params(axis="both", which="major", labelsize=8)

# Make inset pop with a solid background and clear border
ax_inset.set_facecolor("#FFFFFF")
ax_inset.patch.set_alpha(0.95)
for spine in ax_inset.spines.values():
    spine.set_visible(True)
    spine.set_color("#94A3B8")
    spine.set_linewidth(1.5)

ax_inset.grid(True, linestyle=":", alpha=0.6, color="#CBD5E1")
# ----------------------------------------------------------

fig1.tight_layout()
fig1.savefig(
    SAVE_PATH_PARITY, format="svg", transparent=True, bbox_inches="tight", dpi=600
)
print(
    f"✅ Parity Plot (with Inset) perfectly compiled and saved to: {SAVE_PATH_PARITY}"
)


# ==========================================================
# === PLOT 2: Feature Importances ===
# ==========================================================
fig2, ax2 = plt.subplots(figsize=(5.5, 5))

# Use slightly brighter Red-Blue palette
colors_fi = ["#2878C7", "#92C5DE", "#D32F2F"]

bars = ax2.barh(
    sorted_features, sorted_importances, color=colors_fi, height=0.5, alpha=0.9
)
ax2.set_xlabel("Relative Importance (Gini)", fontweight="bold", labelpad=8)
ax2.set_title("Feature Influence on Quality", fontweight="bold", pad=12)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.spines["left"].set_visible(False)
ax2.xaxis.grid(True, linestyle="--", alpha=0.6, color="#CBD5E1")
ax2.set_axisbelow(True)

for bar in bars:
    width = bar.get_width()
    ax2.text(
        width + 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.2f}",
        ha="left",
        va="center",
        fontweight="bold",
        color="#1E293B",
        fontsize=9,
    )
ax2.set_xlim(0, max(sorted_importances) + 0.15)

fig2.tight_layout()
fig2.savefig(
    SAVE_PATH_IMPORTANCE, format="svg", transparent=True, bbox_inches="tight", dpi=600
)
print(
    f"✅ Feature Importance Plot perfectly compiled and saved to: {SAVE_PATH_IMPORTANCE}"
)


# ==========================================================
# === PLOT 3: Model Comparison ===
# ==========================================================
fig3, ax3 = plt.subplots(figsize=(5.5, 5))

# Random Forest gets the brighter Red (best), others get the brighter Blue
colors_comp = [
    "#D32F2F" if "Random Forest" in name else "#2878C7" for name in sorted_model_names
]
bars_comp = ax3.barh(
    sorted_model_names, sorted_model_maes, color=colors_comp, height=0.5, alpha=0.9
)

ax3.set_xlabel("LOOCV Mean Absolute Error", fontweight="bold", labelpad=8)
ax3.set_title("Algorithm Comparison", fontweight="bold", pad=12)
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.spines["left"].set_visible(False)
ax3.xaxis.grid(True, linestyle="--", alpha=0.6, color="#CBD5E1")
ax3.set_axisbelow(True)

for bar in bars_comp:
    width = bar.get_width()
    ax3.text(
        width + 0.5,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.2f}",
        ha="left",
        va="center",
        fontweight="bold",
        color="#1E293B",
        fontsize=9,
    )
ax3.set_xlim(0, max(sorted_model_maes) + 5.0)

fig3.tight_layout()
fig3.savefig(
    SAVE_PATH_COMPARISON, format="svg", transparent=True, bbox_inches="tight", dpi=600
)
print(
    f"✅ Model Comparison Plot perfectly compiled and saved to: {SAVE_PATH_COMPARISON}"
)

plt.show()
