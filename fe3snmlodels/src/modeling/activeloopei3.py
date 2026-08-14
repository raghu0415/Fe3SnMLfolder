import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path

# --- 1. DIRECTORY & DATA SETUP ---
try:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
except NameError:
    PROJECT_ROOT = Path.cwd()

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "active_learning_data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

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

# Standardize features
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
rmse = np.sqrt(mean_squared_error(y, y_pred_cv))

# --- 4. FEATURE IMPORTANCES ---
rf.fit(X_scaled, y)
importances = rf.feature_importances_
feature_names = ["Flux Ratio\n(Fe/Sn)", "Filament\nPower", "Substrate RHEED\nQuality"]
indices = np.argsort(importances)
sorted_importances = importances[indices]
sorted_features = [feature_names[i] for i in indices]

# --- 5. MODEL COMPARISON (RF vs XGBoost vs GPR vs Bayesian Ridge) ---
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=3, random_state=42
    ),
    "XGBoost": GradientBoostingRegressor(
        n_estimators=100, max_depth=3, random_state=42
    ),
    "Gaussian Process\n(GPR)": GaussianProcessRegressor(
        kernel=Matern(nu=2.5) + WhiteKernel(noise_level=1),
        normalize_y=True,
        random_state=42,
    ),
    "Bayesian Ridge": BayesianRidge(),
}

mae_results = {}
for name, model in models.items():
    preds = np.zeros_like(y)
    for train_index, test_index in loo.split(X_scaled):
        model.fit(X_scaled[train_index], y[train_index])
        preds[test_index] = model.predict(X_scaled[test_index])
    mae_results[name] = mean_absolute_error(y, preds)

sorted_model_names = sorted(mae_results, key=mae_results.get, reverse=True)
sorted_model_maes = [mae_results[n] for n in sorted_model_names]

# --- 6. PRX PUBLICATION STYLING & PLOTTING ---
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["font.size"] = 10

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.8))

# PLOT 1: Random Forest Validation
min_val, max_val = (
    min(y.min(), y_pred_cv.min()) - 10,
    max(y.max(), y_pred_cv.max()) + 10,
)
ax1.fill_between(
    [min_val, max_val],
    [min_val - 10, max_val - 10],
    [min_val + 10, max_val + 10],
    color="#B2182B",
    alpha=0.1,
    label=r"$\pm 10$ Error Margin",
    zorder=1,
)
ax1.plot(
    [min_val, max_val],
    [min_val, max_val],
    color="#B2182B",
    linestyle="--",
    linewidth=2,
    zorder=2,
)
ax1.scatter(
    y[:-3],
    y_pred_cv[:-3],
    c="#2166AC",
    s=60,
    edgecolors="white",
    linewidth=1.0,
    alpha=0.9,
    zorder=3,
    label="Historical Data",
)
latest_x, latest_y = y[-3:], y_pred_cv[-3:]
ax1.scatter(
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
for x_val, y_val, run_idx in zip(latest_x, latest_y, range(len(y) - 2, len(y) + 1)):
    ax1.annotate(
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

ax1.set_xlabel("Actual Holistic Score", fontweight="bold", labelpad=8)
ax1.set_ylabel("LOOCV Predicted Score", fontweight="bold", labelpad=8)
ax1.set_title("Random Forest Model Validation", fontweight="bold", pad=12)
ax1.set_xlim(min_val, max_val)
ax1.set_ylim(min_val, max_val)
ax1.text(
    0.05,
    0.95,
    f"N = {len(y)} Growths\nMAE = {mae:.2f}\nRMSE = {rmse:.2f}",
    transform=ax1.transAxes,
    fontsize=9,
    va="top",
    bbox=dict(
        boxstyle="round,pad=0.5", facecolor="white", edgecolor="#CBD5E1", alpha=0.9
    ),
    zorder=6,
)
ax1.legend(loc="lower right", fontsize=8, framealpha=0.9, edgecolor="#CBD5E1")
ax1.grid(True, linestyle=":", alpha=0.6, color="#94A3B8")

# PLOT 2: Feature Importances
bars = ax2.barh(
    sorted_features, sorted_importances, color="#2166AC", height=0.5, alpha=0.9
)
ax2.set_xlabel("Relative Importance (Gini)", fontweight="bold", labelpad=8)
ax2.set_title("Feature Influence on Quality", fontweight="bold", pad=12)
for spine in ["top", "right", "left"]:
    ax2.spines[spine].set_visible(False)
ax2.xaxis.grid(True, linestyle="--", alpha=0.6, color="#CBD5E1")
for bar in bars:
    ax2.text(
        bar.get_width() + 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{bar.get_width():.2f}",
        ha="left",
        va="center",
        fontweight="bold",
        color="#1E293B",
        fontsize=9,
    )
ax2.set_xlim(0, max(sorted_importances) + 0.15)

# PLOT 3: Model Comparison
colors = [
    "#2166AC" if "Random Forest" in name else "#94A3B8" for name in sorted_model_names
]
bars_comp = ax3.barh(
    sorted_model_names, sorted_model_maes, color=colors, height=0.5, alpha=0.9
)
ax3.set_xlabel("LOOCV Mean Absolute Error", fontweight="bold", labelpad=8)
ax3.set_title("Algorithm Comparison", fontweight="bold", pad=12)
for spine in ["top", "right", "left"]:
    ax3.spines[spine].set_visible(False)
ax3.xaxis.grid(True, linestyle="--", alpha=0.6, color="#CBD5E1")
for bar in bars_comp:
    ax3.text(
        bar.get_width() + 0.5,
        bar.get_y() + bar.get_height() / 2,
        f"{bar.get_width():.2f}",
        ha="left",
        va="center",
        fontweight="bold",
        color="#1E293B",
        fontsize=9,
    )
ax3.set_xlim(0, max(sorted_model_maes) + 5.0)

plt.tight_layout(w_pad=3.0)
save_path_1 = REPORTS_DIR / "fig_rf_diagnostics_extended.svg"
plt.savefig(save_path_1, format="svg", transparent=True, bbox_inches="tight", dpi=600)
print(f"✅ Extended Diagnostics Figure saved to: {save_path_1}")
plt.close()

# --- 7. VISUALIZING GPR KERNEL COLLAPSE & RF (1D SLICE) ---
print("\nGenerating GPR 1D Slice with RF overlay...")

gpr_model = GaussianProcessRegressor(
    kernel=Matern(nu=2.5) + WhiteKernel(noise_level=1),
    normalize_y=True,
    random_state=42,
    n_restarts_optimizer=5,
)
gpr_model.fit(X_scaled, y)

# Ensure RF is fit to full dataset for the overlay
rf_overlay = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
rf_overlay.fit(X_scaled, y)

fp_min, fp_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
fp_test = np.linspace(fp_min, fp_max, 200)

X_test_1d = np.zeros((200, 3))
X_test_1d[:, 1] = fp_test

y_pred_gpr, y_std_gpr = gpr_model.predict(X_test_1d, return_std=True)
y_pred_rf_overlay = rf_overlay.predict(X_test_1d)  # RF Prediction for GPR overlay

fp_mean, fp_std = X[:, 1].mean(), X[:, 1].std()
fp_test_unscaled = fp_test * fp_std + fp_mean
fp_actual_unscaled = X[:, 1]

fig_gpr, ax_gpr = plt.subplots(figsize=(8, 5.5))

# GPR Prediction
ax_gpr.plot(
    fp_test_unscaled,
    y_pred_gpr,
    color="#B2182B",
    linewidth=3,
    label="GPR Prediction (Mean)",
)
ax_gpr.fill_between(
    fp_test_unscaled,
    y_pred_gpr - 2 * y_std_gpr,
    y_pred_gpr + 2 * y_std_gpr,
    color="#B2182B",
    alpha=0.15,
    label=r"95% Confidence ($\pm 2\sigma$)",
)

# RF Overlay Prediction
ax_gpr.plot(
    fp_test_unscaled,
    y_pred_rf_overlay,
    color="#2166AC",
    linewidth=3,
    linestyle="-",
    label="Random Forest (Non-linear)",
)

# Scatter Data
ax_gpr.scatter(
    fp_actual_unscaled,
    y,
    color="#1E293B",
    s=70,
    edgecolors="white",
    linewidth=1.0,
    alpha=0.85,
    zorder=3,
    label="Actual Growths",
)

ax_gpr.set_xlabel("Filament Power (W)", fontweight="bold", labelpad=8)
ax_gpr.set_ylabel("Holistic Score", fontweight="bold", labelpad=8)
ax_gpr.set_title("GPR Kernel Collapse vs Random Forest", fontweight="bold", pad=12)

ax_gpr.text(
    0.05,
    0.05,
    "Notice how the GPR prediction line flattens completely,\nignoring the local trends that the Random Forest captures.",
    transform=ax_gpr.transAxes,
    fontsize=9,
    fontweight="bold",
    color="#1E293B",
    bbox=dict(
        boxstyle="round,pad=0.6", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.9
    ),
    zorder=4,
)
ax_gpr.legend(loc="upper right", framealpha=0.9, edgecolor="#CBD5E1")
ax_gpr.grid(True, linestyle=":", alpha=0.6, color="#94A3B8")

plt.tight_layout()
collapse_save_path = REPORTS_DIR / "fig_gpr_collapse_1d.svg"
plt.savefig(
    collapse_save_path, format="svg", transparent=True, bbox_inches="tight", dpi=600
)
print(f"✅ GPR vs RF Figure saved to: {collapse_save_path}")
plt.close()

# --- 8. VISUALIZING BAYESIAN RIDGE LIMITATIONS (1D SLICE) ---
print("\nGenerating Bayesian Ridge vs RF 1D Slice...")

br_model = BayesianRidge()
rf_model = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)

br_model.fit(X_scaled, y)
rf_model.fit(X_scaled, y)

fp_min, fp_max = X_scaled[:, 1].min() - 0.5, X_scaled[:, 1].max() + 0.5
fp_test_br = np.linspace(fp_min, fp_max, 200)

X_test_1d_br = np.zeros((200, 3))
X_test_1d_br[:, 1] = fp_test_br

y_pred_br, y_std_br = br_model.predict(X_test_1d_br, return_std=True)
y_pred_rf = rf_model.predict(X_test_1d_br)

fp_test_unscaled_br = fp_test_br * fp_std + fp_mean

fig_br, ax_br = plt.subplots(figsize=(8, 5.5))
ax_br.plot(
    fp_test_unscaled_br,
    y_pred_br,
    color="#94A3B8",
    linewidth=3,
    linestyle="--",
    label="Bayesian Ridge (Linear)",
)
ax_br.fill_between(
    fp_test_unscaled_br,
    y_pred_br - y_std_br,
    y_pred_br + y_std_br,
    color="#94A3B8",
    alpha=0.15,
    label=r"BR Uncertainty ($\pm 1\sigma$)",
)
ax_br.plot(
    fp_test_unscaled_br,
    y_pred_rf,
    color="#2166AC",
    linewidth=3,
    label="Random Forest (Non-linear)",
)
ax_br.scatter(
    fp_actual_unscaled,
    y,
    color="#1E293B",
    s=70,
    edgecolors="white",
    linewidth=1.0,
    alpha=0.85,
    zorder=3,
    label="Actual Growths",
)

ax_br.set_xlabel("Filament Power (W)", fontweight="bold", labelpad=8)
ax_br.set_ylabel("Holistic Score", fontweight="bold", labelpad=8)
ax_br.set_title(
    "The Linear Trap: Why Bayesian Ridge Underperforms", fontweight="bold", pad=12
)

ax_br.text(
    0.05,
    0.05,
    "Bayesian Ridge forces a monotonic line through a curved space.\nIt completely misses the high-quality 'Goldilocks zone' captured by the RF.",
    transform=ax_br.transAxes,
    fontsize=9,
    fontweight="bold",
    color="#1E293B",
    bbox=dict(
        boxstyle="round,pad=0.6", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.9
    ),
    zorder=4,
)
ax_br.legend(loc="upper right", framealpha=0.9, edgecolor="#CBD5E1")
ax_br.grid(True, linestyle=":", alpha=0.6, color="#94A3B8")

plt.tight_layout()
br_save_path = REPORTS_DIR / "fig_br_vs_rf_1d.svg"
plt.savefig(br_save_path, format="svg", transparent=True, bbox_inches="tight", dpi=600)
print(f"✅ Bayesian Ridge figure saved to: {br_save_path}")
plt.close()

# --- 9. VISUALIZING XGBOOST OVERFITTING VS RF ENSEMBLE ---
print("\nGenerating XGBoost vs RF Overfitting Analysis...")

rf_train_mae = mean_absolute_error(y, rf_model.predict(X_scaled))
xgb_train_mae = mean_absolute_error(y, models["XGBoost"].predict(X_scaled))
rf_val_mae = mae_results["Random Forest"]
xgb_val_mae = mae_results["XGBoost"]

# Use the br test grid for consistent x-axis bounds
y_pred_xgb = models["XGBoost"].predict(X_test_1d_br)

fig_xgb, (ax_bar, ax_line) = plt.subplots(1, 2, figsize=(14, 5.5))

labels = ["Random Forest", "XGBoost"]
x = np.arange(len(labels))
width = 0.35

rects1 = ax_bar.bar(
    x - width / 2,
    [rf_train_mae, xgb_train_mae],
    width,
    label="Training Error (Memorization)",
    color="#94A3B8",
    alpha=0.9,
)
rects2 = ax_bar.bar(
    x + width / 2,
    [rf_val_mae, xgb_val_mae],
    width,
    label="LOOCV Error (Generalization)",
    color=["#2166AC", "#B2182B"],
    alpha=0.9,
)

ax_bar.set_ylabel("Mean Absolute Error", fontweight="bold", labelpad=8)
ax_bar.set_title("The Generalization Gap", fontweight="bold", pad=12)
ax_bar.set_xticks(x)
ax_bar.set_xticklabels(labels, fontweight="bold")
ax_bar.legend(loc="upper left", framealpha=0.9, edgecolor="#CBD5E1")
ax_bar.grid(True, axis="y", linestyle=":", alpha=0.6, color="#CBD5E1")
for spine in ["top", "right"]:
    ax_bar.spines[spine].set_visible(False)

for rect in rects1 + rects2:
    height = rect.get_height()
    ax_bar.annotate(
        f"{height:.2f}",
        xy=(rect.get_x() + rect.get_width() / 2, height),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=9,
        color="#1E293B",
    )

ax_line.plot(
    fp_test_unscaled_br,
    y_pred_xgb,
    color="#B2182B",
    linewidth=2.5,
    alpha=0.85,
    label="XGBoost (Overfitted)",
)
ax_line.plot(
    fp_test_unscaled_br,
    y_pred_rf,
    color="#2166AC",
    linewidth=3.5,
    label="Random Forest (Robust)",
)
ax_line.scatter(
    fp_actual_unscaled,
    y,
    color="#1E293B",
    s=70,
    edgecolors="white",
    linewidth=1.0,
    alpha=0.9,
    zorder=3,
    label="Actual Growths",
)

ax_line.set_xlabel("Filament Power (W)", fontweight="bold", labelpad=8)
ax_line.set_ylabel("Holistic Score", fontweight="bold", labelpad=8)
ax_line.set_title("1D Profile: Noise Memorization", fontweight="bold", pad=12)
ax_line.legend(loc="lower center", framealpha=0.9, edgecolor="#CBD5E1")
ax_line.grid(True, linestyle=":", alpha=0.6, color="#94A3B8")

plt.tight_layout(w_pad=4.0)
xgb_save_path = REPORTS_DIR / "fig_xgb_vs_rf_overfit.svg"
plt.savefig(xgb_save_path, format="svg", transparent=True, bbox_inches="tight", dpi=600)
print(f"✅ XGBoost vs RF Overfitting figure saved to: {xgb_save_path}")
plt.close()
