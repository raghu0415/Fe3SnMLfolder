import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# --- 1. DIRECTORY & DATA SETUP ---
try:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
except NameError:
    PROJECT_ROOT = Path.cwd()

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "active_learning_data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SAVE_PATH = REPORTS_DIR / "fig_knn_diagnostics.svg"

# --- 2. LOAD & PREP ALL 21 GROWTHS ---
if not DATA_FILE.exists():
    print("Warning: Real data not found. Using synthetic benchmark data.")
    np.random.seed(42)
    df_filled = pd.DataFrame(
        {
            "flux_ratio": np.random.uniform(0.5, 1.2, 21),
            "filamentpower": np.random.uniform(3.0, 4.5, 21),
            "Sub_RHEED_Master": np.random.uniform(0, 10, 21),
            "Score_Holistic": np.random.uniform(20, 95, 21),
        }
    )
else:
    df = pd.read_csv(DATA_FILE)
    df_filled = df.copy()
    features = ["flux_ratio", "filamentpower", "Sub_RHEED_Master"]
    for col in features + ["Score_Holistic"]:
        if col in df_filled.columns:
            df_filled[col] = df_filled[col].fillna(df_filled[col].mean())

X = df_filled[["flux_ratio", "filamentpower", "Sub_RHEED_Master"]].values
y = df_filled["Score_Holistic"].values

# Standard scaling is ABSOLUTELY CRITICAL for KNN because it calculates physical Euclidean distance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 3. FIND OPTIMAL K USING LOOCV ---
k_range = range(1, 15)
mae_scores = []
loo = LeaveOneOut()

print("Tuning K-Nearest Neighbors...")
for k in k_range:
    knn = KNeighborsRegressor(
        n_neighbors=k, weights="distance"
    )  # 'distance' weights closer points more
    y_pred_cv = np.zeros_like(y)

    for train_index, test_index in loo.split(X_scaled):
        knn.fit(X_scaled[train_index], y[train_index])
        y_pred_cv[test_index] = knn.predict(X_scaled[test_index])

    mae_scores.append(mean_absolute_error(y, y_pred_cv))

# Identify the best k
optimal_k = k_range[np.argmin(mae_scores)]
best_mae = np.min(mae_scores)
print(f"Optimal number of neighbors: k={optimal_k} (MAE = {best_mae:.2f})")

# --- 4. GET PREDICTIONS FOR OPTIMAL K ---
knn_opt = KNeighborsRegressor(n_neighbors=optimal_k, weights="distance")
y_pred_opt = np.zeros_like(y)

for train_index, test_index in loo.split(X_scaled):
    knn_opt.fit(X_scaled[train_index], y[train_index])
    y_pred_opt[test_index] = knn_opt.predict(X_scaled[test_index])

rmse = np.sqrt(mean_squared_error(y, y_pred_opt))
residuals = y - y_pred_opt

# --- 5. PRX PUBLICATION STYLING & PLOTTING ---
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["font.size"] = 10

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.8))

# === PLOT 1: Hyperparameter Tuning (Optimal k) ===
ax1.plot(
    k_range,
    mae_scores,
    marker="o",
    markersize=8,
    color="#2166AC",
    linewidth=2.5,
    zorder=3,
)
ax1.axvline(x=optimal_k, color="#B2182B", linestyle="--", linewidth=2, zorder=1)
ax1.scatter(
    [optimal_k],
    [best_mae],
    color="#FFD700",
    s=150,
    marker="*",
    edgecolor="black",
    zorder=4,
)

ax1.set_xlabel("Number of Neighbors ($k$)", fontweight="bold", labelpad=8)
ax1.set_ylabel("LOOCV Mean Absolute Error", fontweight="bold", labelpad=8)
ax1.set_title("KNN Hyperparameter Tuning", fontweight="bold", pad=12)
ax1.grid(True, linestyle=":", alpha=0.6, color="#CBD5E1")
ax1.set_axisbelow(True)
ax1.set_xticks(k_range)

# === PLOT 2: KNN Validation (Parity Plot) ===
min_val = min(y.min(), y_pred_opt.min()) - 10
max_val = max(y.max(), y_pred_opt.max()) + 10

# +- 10 Error Margin Shading
ax2.fill_between(
    [min_val, max_val],
    [min_val - 10, max_val - 10],
    [min_val + 10, max_val + 10],
    color="#B2182B",
    alpha=0.1,
    label=r"$\pm 10$ Error Margin",
    zorder=1,
)
# Ideal Performance Line
ax2.plot(
    [min_val, max_val],
    [min_val, max_val],
    color="#B2182B",
    linestyle="--",
    linewidth=2,
    zorder=2,
)

# Older Growths
ax2.scatter(
    y[:-3],
    y_pred_opt[:-3],
    c="#2166AC",
    s=60,
    edgecolors="white",
    linewidth=1.0,
    alpha=0.9,
    zorder=3,
    label="Historical Data",
)
# Latest 3 Growths (Highlighted as Stars)
latest_x, latest_y = y[-3:], y_pred_opt[-3:]
ax2.scatter(
    latest_x,
    latest_y,
    c="#FFD700",
    s=180,
    marker="*",
    edgecolors="black",
    linewidth=1.0,
    zorder=4,
    label="Latest 3 Growths",
)

# Annotate Latest Growths
run_numbers = range(len(y) - 2, len(y) + 1)
for x_val, y_val, run_idx in zip(latest_x, latest_y, run_numbers):
    ax2.annotate(
        f"Run {run_idx}",
        (x_val, y_val),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=8,
        fontweight="bold",
        color="#1E293B",
        zorder=5,
    )

ax2.set_xlabel("Actual Holistic Score", fontweight="bold", labelpad=8)
ax2.set_ylabel("LOOCV Predicted Score", fontweight="bold", labelpad=8)
ax2.set_title(f"KNN Validation ($k={optimal_k}$)", fontweight="bold", pad=12)
ax2.set_xlim(min_val, max_val)
ax2.set_ylim(min_val, max_val)

metrics_text = f"N = {len(y)} Growths\nMAE = {best_mae:.2f}\nRMSE = {rmse:.2f}"
ax2.text(
    0.05,
    0.95,
    metrics_text,
    transform=ax2.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round,pad=0.5", facecolor="white", edgecolor="#CBD5E1", alpha=0.9
    ),
    zorder=6,
)
ax2.legend(loc="lower right", fontsize=8, framealpha=0.9, edgecolor="#CBD5E1")
ax2.grid(True, linestyle=":", alpha=0.6, color="#94A3B8")
ax2.set_axisbelow(True)

# === PLOT 3: Residuals (Error Distribution) ===
# Positive residual means Actual > Predicted (Model Underpredicted)
# Negative residual means Actual < Predicted (Model Overpredicted)
ax3.scatter(
    y_pred_opt,
    residuals,
    c="#2166AC",
    s=60,
    edgecolors="white",
    linewidth=1.0,
    alpha=0.9,
    zorder=3,
)
ax3.axhline(0, color="#1E293B", linestyle="--", linewidth=2, zorder=2)
ax3.fill_between(
    [min_val, max_val], [-10, -10], [10, 10], color="#B2182B", alpha=0.1, zorder=1
)

ax3.set_xlabel("Predicted Holistic Score", fontweight="bold", labelpad=8)
ax3.set_ylabel("Residual (Actual - Predicted)", fontweight="bold", labelpad=8)
ax3.set_title("Prediction Residuals", fontweight="bold", pad=12)
ax3.set_xlim(min_val, max_val)

# Symmetrical Y-axis for residuals
max_res = max(abs(residuals.min()), abs(residuals.max())) + 5
ax3.set_ylim(-max_res, max_res)
ax3.grid(True, linestyle=":", alpha=0.6, color="#CBD5E1")
ax3.set_axisbelow(True)

plt.tight_layout(w_pad=3.0)

# Save as high-res scalable vector graphic
plt.savefig(SAVE_PATH, format="svg", transparent=True, bbox_inches="tight", dpi=600)
print(f"✅ KNN Diagnostics perfectly compiled and saved to: {SAVE_PATH}")
plt.show()
