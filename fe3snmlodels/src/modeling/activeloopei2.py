import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import norm
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "active_learning_data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"

# PHYSICAL CHAMBER LIMITS
FR_MIN = 0.46728972
FR_MAX = 1.291989664
P_MIN = 3.145
P_MAX = 4.6656


def show_leaderboard(df, n=3):
    print(f"\n🏆 TOP {n} HISTORICAL FILMS (Score_Holistic)")
    print("-" * 65)
    top_films = df.nlargest(n, "Score_Holistic")
    for i, (_, row) in enumerate(top_films.iterrows(), 1):
        print(
            f" #{i} | Score: {row['Score_Holistic']:>5.1f} | Flux: {row['flux_ratio']:.3f} | Power: {row['filamentpower']:.3f}"
        )
    print("-" * 65)


def calculate_ei(mu, std, best_val, xi=0.01):
    """Calculates Expected Improvement."""
    std = np.maximum(std, 1e-9)
    z = (mu - best_val - xi) / std
    return (mu - best_val - xi) * norm.cdf(z) + std * norm.pdf(z)


# def generate_diagnostic_plots(rf, X, y):
#     """Generates Feature Importance and Historical Trend graphics."""
#     REPORTS_DIR.mkdir(parents=True, exist_ok=True)

#     # 1. Feature Importance (Permutation)
#     print("\n📊 PARAMETER SIGNAL STRENGTH (Permutation Importance)")
#     print("-" * 65)

#     result = permutation_importance(rf, X, y, n_repeats=10, random_state=42)
#     importances = result.importances_mean

#     # Normalize to percentage for easier reading
#     importances_pct = (importances / importances.sum()) * 100
#     indices = np.argsort(importances_pct)

#     for i in indices[::-1]:
#         print(f"   {X.columns[i]:<20} | Signal Strength: {importances_pct[i]:.1f}%")

#     # --- Plot: Feature Importance ---
#     plt.figure(figsize=(8, 5))
#     sns.barplot(
#         x=importances_pct[indices], y=np.array(X.columns)[indices], palette="viridis"
#     )
#     plt.title(
#         "Random Forest: Parameter Signal Strength", fontsize=14, fontweight="bold"
#     )
#     plt.xlabel("Impact on Predictive Accuracy (%)", fontsize=12)
#     plt.tight_layout()
#     plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=300)
#     plt.close()

#     # --- Plot: Historical Trend ---
#     plt.figure(figsize=(10, 4))
#     plt.plot(
#         range(1, len(y) + 1),
#         y.values,
#         marker="o",
#         linestyle="-",
#         color="#2c3e50",
#         linewidth=2,
#     )
#     plt.axhline(
#         y.max(),
#         color="#e74c3c",
#         linestyle="--",
#         linewidth=2,
#         label=f"Champion ({y.max():.1f})",
#     )
#     plt.fill_between(range(1, len(y) + 1), y.values, alpha=0.2, color="#3498db")
#     plt.title("Historical Growth Score Trajectory", fontsize=14, fontweight="bold")
#     plt.xlabel("Growth Iteration (Chronological)", fontsize=12)
#     plt.ylabel("Holistic Score (0-100)", fontsize=12)
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
#     plt.savefig(REPORTS_DIR / "historical_trend.png", dpi=300)
#     plt.close()


def generate_diagnostic_plots(rf, X, y, y_pred_loocv=None):
    """Generates Feature Importance, Historical Trend, Recent Evolution, and Parity graphics."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n📊 GENERATING DIAGNOSTIC GRAPHICS...")
    print("-" * 65)

    # ==========================================
    # 1. Feature Importance (Permutation)
    # ==========================================
    result = permutation_importance(rf, X, y, n_repeats=10, random_state=42)
    importances_pct = (result.importances_mean / result.importances_mean.sum()) * 100
    indices = np.argsort(importances_pct)

    plt.figure(figsize=(8, 5))
    sns.barplot(
        x=importances_pct[indices], y=np.array(X.columns)[indices], palette="viridis"
    )
    plt.title(
        "Random Forest: Parameter Signal Strength", fontsize=14, fontweight="bold"
    )
    plt.xlabel("Impact on Predictive Accuracy (%)", fontsize=12)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=300)
    plt.close()

    # ==========================================
    # 2. Historical Trend (The Climb)
    # ==========================================
    plt.figure(figsize=(10, 4))
    plt.plot(
        range(1, len(y) + 1),
        y.values,
        marker="o",
        linestyle="-",
        color="#2c3e50",
        linewidth=2,
    )
    plt.axhline(
        y.max(),
        color="#e74c3c",
        linestyle="--",
        linewidth=2,
        label=f"Champion ({y.max():.1f})",
    )
    plt.fill_between(range(1, len(y) + 1), y.values, alpha=0.2, color="#3498db")
    plt.title("Historical Growth Score Trajectory", fontsize=14, fontweight="bold")
    plt.xlabel("Growth Iteration (Chronological)", fontsize=12)
    plt.ylabel("Holistic Score (0-100)", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "historical_trend.png", dpi=300)
    plt.close()

    # ==========================================
    # 3. Evolution Analysis (Error Stabilization)
    # ==========================================
    print("🔬 EVOLUTION ANALYSIS (Error Stabilization Check)")

    n_total = len(X)
    start_n = 5  # Start from 5 growths to show the full historical stabilization
    recent_ns = range(start_n, n_total + 1)
    recent_maes = []
    loo = LeaveOneOut()

    for n in recent_ns:
        X_sub = X.iloc[:n]
        y_sub = y.iloc[:n]

        y_t, y_p = [], []
        rf_temp = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)

        # Calculate MAE for this point in history
        for tr, te in loo.split(X_sub):
            rf_temp.fit(X_sub.iloc[tr], y_sub.iloc[tr])
            y_t.append(y_sub.iloc[te].values[0])
            y_p.append(rf_temp.predict(X_sub.iloc[te])[0])

        mae = mean_absolute_error(y_t, y_p)
        recent_maes.append(mae)

        print(f"\n   [Model trained on {n} growths]")
        print(f"      -> Overall LOOCV MAE: {mae:.2f}")

        if n < n_total:
            # Predict the *next* unseen point
            rf_temp.fit(X_sub, y_sub)
            next_actual = y.iloc[n]
            next_pred = rf_temp.predict(X.iloc[[n]])[0]
            if (
                n >= n_total - 2
            ):  # Only print blind predictions for the last few to avoid terminal spam
                print(f"      -> Blind Prediction for Growth #{n + 1}:")
                print(
                    f"         Predicted: {next_pred:.1f} | Actual: {next_actual:.1f} | Missed by: {abs(next_pred - next_actual):.1f}"
                )
        else:
            print(f"      -> (Current State - Ready to predict unseen Growth #{n + 1})")

    # Plot the specific error shift over the growths
    plt.figure(figsize=(8, 4))
    plt.plot(
        list(recent_ns),
        recent_maes,
        marker="s",
        color="#e74c3c",
        linewidth=2.5,
        markersize=8,
    )
    plt.title(
        "Model Error Evolution (Stabilization Check)", fontsize=14, fontweight="bold"
    )
    plt.xlabel("Total Growths Trained On (N)", fontsize=12)
    plt.ylabel("LOOCV Error (MAE - Lower is Better)", fontsize=12)
    plt.xticks(list(recent_ns))
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "recent_error_shift.png", dpi=300)
    plt.close()

    # ==========================================
    # 4. Parity Plot (Predicted vs Actual)
    # ==========================================
    if y_pred_loocv is not None:
        y_true_full = y.values
        y_pred_full = y_pred_loocv
    else:
        from sklearn.model_selection import cross_val_predict

        y_true_full = y.values
        y_pred_full = cross_val_predict(
            RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42),
            X,
            y,
            cv=LeaveOneOut(),
        )

    plt.figure(figsize=(6, 6))
    plt.scatter(
        y_true_full, y_pred_full, color="#2980b9", edgecolors="black", s=80, zorder=5
    )

    min_val = min(min(y_true_full), min(y_pred_full)) - 5
    max_val = max(max(y_true_full), max(y_pred_full)) + 5
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2,
        zorder=1,
        label="Perfect Prediction",
    )

    plt.title("Random Forest Parity Plot", fontsize=14, fontweight="bold")
    plt.xlabel("Actual Score (Laboratory Result)", fontsize=12)
    plt.ylabel("Predicted Score (AI LOOCV)", fontsize=12)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "parity_plot.png", dpi=300)
    plt.close()

    print("\n   ✅ All diagnostic graphics successfully saved to /reports/")


def plot_decision_landscape(X, y, rf, default_sub, suggestions):
    """Generates a 2D topographical map of the chamber's predicted scores."""
    print(f"\n🎨 Generating Growth Landscape and Diagnostic Maps...")

    res = 100
    fr_vals = np.linspace(FR_MIN, FR_MAX, res)
    p_vals = np.linspace(P_MIN, P_MAX, res)
    FR, P = np.meshgrid(fr_vals, p_vals)

    grid_points = np.array(
        [[fr, p] + list(default_sub) for fr, p in zip(FR.ravel(), P.ravel())]
    )

    tree_preds = np.array([tree.predict(grid_points) for tree in rf.estimators_])
    mu = tree_preds.mean(axis=0).reshape(res, res)

    plt.figure(figsize=(12, 8))
    sns.set_style("white")

    cp = plt.contourf(FR, P, mu, levels=50, cmap="magma", alpha=0.9)
    plt.colorbar(cp, label="Predicted Holistic Score (0-100)")

    plt.scatter(
        X["flux_ratio"],
        X["filamentpower"],
        c="white",
        edgecolors="black",
        s=100,
        marker="o",
        label="Historical Growths",
        zorder=5,
    )

    plt.scatter(
        suggestions["EI_Local"][0][0],
        suggestions["EI_Local"][0][1],
        color="lime",
        s=300,
        marker="*",
        edgecolors="black",
        label="NEXT BEST (Safe)",
        zorder=10,
    )

    plt.scatter(
        suggestions["EI_Global"][0][0],
        suggestions["EI_Global"][0][1],
        color="cyan",
        s=300,
        marker="*",
        edgecolors="black",
        label="NEXT BEST (Explorer)",
        zorder=10,
    )

    plt.title(
        "MBE Growth Landscape: Fe3Sn Holistic Optimization",
        fontsize=16,
        fontweight="bold",
    )
    plt.xlabel("Flux Ratio (Fe/Sn)", fontsize=12)
    plt.ylabel("Filament Power (V)", fontsize=12)
    plt.legend(loc="upper right", frameon=True)

    output_path = REPORTS_DIR / "growth_landscape.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✅ Graphics saved successfully to: {REPORTS_DIR.name}/")
    plt.close()


def run_bayesian_optimization(X, y):
    """Calculates suggestions using both UCB and EI strategies."""
    rf = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
    rf.fit(X, y)

    current_best = y.max()
    top_q_mask = y >= y.quantile(0.75)
    default_sub = X.iloc[top_q_mask.values, 2:].median().values

    # Grid Setup: GLOBAL
    fr_grid_g, p_grid_g = np.meshgrid(
        np.linspace(FR_MIN, FR_MAX, 100), np.linspace(P_MIN, P_MAX, 100)
    )
    sim_data_g = np.array(
        [
            [fr, p] + list(default_sub)
            for fr, p in zip(fr_grid_g.ravel(), p_grid_g.ravel())
        ]
    )

    # Grid Setup: LOCAL
    best_idx_hist = y.idxmax()
    best_fr, best_p = (
        X.loc[best_idx_hist, "flux_ratio"],
        X.loc[best_idx_hist, "filamentpower"],
    )
    fr_min_l, fr_max_l = max(FR_MIN, best_fr * 0.85), min(FR_MAX, best_fr * 1.15)
    p_min_l, p_max_l = max(P_MIN, best_p * 0.90), min(P_MAX, best_p * 1.10)
    fr_grid_l, p_grid_l = np.meshgrid(
        np.linspace(fr_min_l, fr_max_l, 100), np.linspace(p_min_l, p_max_l, 100)
    )
    sim_data_l = np.array(
        [
            [fr, p] + list(default_sub)
            for fr, p in zip(fr_grid_l.ravel(), p_grid_l.ravel())
        ]
    )

    def get_suggestions(sim_data, kappa=1.5, xi=0.01):
        tree_preds = np.array([tree.predict(sim_data) for tree in rf.estimators_])
        mu, std = tree_preds.mean(axis=0), tree_preds.std(axis=0)

        # UCB
        ucb_scores = mu + (kappa * std)
        idx_ucb = np.argmax(ucb_scores)

        # EI
        ei_scores = calculate_ei(mu, std, current_best, xi=xi)
        idx_ei = np.argmax(ei_scores)

        return (sim_data[idx_ucb], mu[idx_ucb], std[idx_ucb]), (
            sim_data[idx_ei],
            mu[idx_ei],
            std[idx_ei],
        )

    global_ucb, global_ei = get_suggestions(sim_data_g, kappa=1.5, xi=0.1)
    local_ucb, local_ei = get_suggestions(sim_data_l, kappa=0.5, xi=0.01)

    sugs = {
        "UCB_Local": local_ucb,
        "UCB_Global": global_ucb,
        "EI_Local": local_ei,
        "EI_Global": global_ei,
    }

    plot_decision_landscape(X, y, rf, default_sub, sugs)
    return sugs


def run_active_learning():
    """Main execution loop for Active Learning."""
    if not DATA_FILE.exists():
        print(f"Error: {DATA_FILE.name} not found. Run activefeatures.py first.")
        return

    df = pd.read_csv(DATA_FILE)
    features = ["flux_ratio", "filamentpower", "Sub_RHEED_Master"]
    target = "Score_Holistic"

    df_c = df.dropna(subset=features + [target]).reset_index(drop=True)
    X, y = df_c[features], df_c[target]

    print("=" * 85)
    print("🚀 ACTIVE LEARNING LOOP: MULTI-STRATEGY OPTIMIZATION")
    print("=" * 85)

    show_leaderboard(df_c)

    # Train a main model to extract diagnostics
    main_rf = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
    main_rf.fit(X, y)

    # Diagnostics LOOCV
    from sklearn.model_selection import cross_val_predict

    y_pred = cross_val_predict(
        RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42),
        X,
        y,
        cv=LeaveOneOut(),
    )
    y_true = y.values

    generate_diagnostic_plots(main_rf, X, y, y_pred_loocv=y_pred)

    print(f"\n🎯 TARGET LENS: {target}")
    print("-" * 65)
    print(
        f"   RandomForest | LOOCV Error (MAE): {mean_absolute_error(y_true, y_pred):.2f}"
    )

    sugs = run_bayesian_optimization(X, y)

    print(f"\n🔭 STRATEGY A: EXPECTED IMPROVEMENT (Beat the Champion)")
    print(
        f"   - Local EI:  Flux {sugs['EI_Local'][0][0]:.3f} | Power {sugs['EI_Local'][0][1]:.3f} (Exp: {sugs['EI_Local'][1]:.1f})"
    )
    print(
        f"   - Global EI: Flux {sugs['EI_Global'][0][0]:.3f} | Power {sugs['EI_Global'][0][1]:.3f} (Exp: {sugs['EI_Global'][1]:.1f})"
    )

    print(f"\n🔭 STRATEGY B: UPPER CONFIDENCE BOUND (Optimistic/Curious)")
    print(
        f"   - Local UCB:  Flux {sugs['UCB_Local'][0][0]:.3f} | Power {sugs['UCB_Local'][0][1]:.3f} (Exp: {sugs['UCB_Local'][1]:.1f})"
    )
    print(
        f"   - Global UCB: Flux {sugs['UCB_Global'][0][0]:.3f} | Power {sugs['UCB_Global'][0][1]:.3f} (Exp: {sugs['UCB_Global'][1]:.1f})"
    )
    print("=" * 85)


def run_sensitivity_analysis():
    """Runs an ablation study by removing the latest growth to see how suggestions shift."""
    if not DATA_FILE.exists():
        print(f"Error: {DATA_FILE.name} not found. Run activefeatures.py first.")
        return

    df = pd.read_csv(DATA_FILE)
    features = ["flux_ratio", "filamentpower", "Sub_RHEED_Master"]
    target = "Score_Holistic"

    df_c = df.dropna(subset=features + [target]).reset_index(drop=True)

    if len(df_c) < 3:
        print("Not enough data points to run sensitivity analysis.")
        return

    X_full, y_full = df_c[features], df_c[target]

    X_minus_one = df_c[features].iloc[:-1]
    y_minus_one = df_c[target].iloc[:-1]
    latest_growth = df_c.iloc[-1]

    print("=" * 85)
    print("🔬 SENSITIVITY ANALYSIS: The 'Inertia' of the Random Forest")
    print("=" * 85)
    print(
        f"Latest Data Point Evaluated: Flux {latest_growth['flux_ratio']:.3f} | Power {latest_growth['filamentpower']:.3f} | Score {latest_growth['Score_Holistic']:.1f}"
    )
    print("-" * 65)

    rf_minus = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
    rf_minus.fit(X_minus_one, y_minus_one)
    best_hist_minus = y_minus_one.max()
    sub_median_minus = (
        X_minus_one.iloc[(y_minus_one >= y_minus_one.quantile(0.75)).values, 2:]
        .median()
        .values
    )

    rf_full = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
    rf_full.fit(X_full, y_full)
    best_hist_full = y_full.max()
    sub_median_full = (
        X_full.iloc[(y_full >= y_full.quantile(0.75)).values, 2:].median().values
    )

    fr_grid, p_grid = np.meshgrid(
        np.linspace(FR_MIN, FR_MAX, 100), np.linspace(P_MIN, P_MAX, 100)
    )

    sim_data_minus = np.array(
        [
            [fr, p] + list(sub_median_minus)
            for fr, p in zip(fr_grid.ravel(), p_grid.ravel())
        ]
    )
    sim_data_full = np.array(
        [
            [fr, p] + list(sub_median_full)
            for fr, p in zip(fr_grid.ravel(), p_grid.ravel())
        ]
    )

    preds_m = np.array([tree.predict(sim_data_minus) for tree in rf_minus.estimators_])
    mu_m, std_m = preds_m.mean(axis=0), preds_m.std(axis=0)
    ei_m = calculate_ei(mu_m, std_m, best_hist_minus, xi=0.01)
    idx_m = np.argmax(ei_m)

    preds_f = np.array([tree.predict(sim_data_full) for tree in rf_full.estimators_])
    mu_f, std_f = preds_f.mean(axis=0), preds_f.std(axis=0)
    ei_f = calculate_ei(mu_f, std_f, best_hist_full, xi=0.01)
    idx_f = np.argmax(ei_f)

    print(f"\n[SCENARIO A: Without Latest Growth]")
    print(
        f"   - Expected Improvement Suggests: Flux {sim_data_minus[idx_m][0]:.3f} | Power {sim_data_minus[idx_m][1]:.3f}"
    )

    print(f"\n[SCENARIO B: With Latest Growth (Current State)]")
    print(
        f"   - Expected Improvement Suggests: Flux {sim_data_full[idx_f][0]:.3f} | Power {sim_data_full[idx_f][1]:.3f}"
    )

    flux_shift = sim_data_full[idx_f][0] - sim_data_minus[idx_m][0]
    power_shift = sim_data_full[idx_f][1] - sim_data_minus[idx_m][1]

    print("-" * 65)
    print(
        f"Δ Shift Caused by Latest Growth: Flux changed by {flux_shift:+.3f}, Power changed by {power_shift:+.3f}"
    )
    print("=" * 85)


if __name__ == "__main__":
    # Choose which function to run by commenting/uncommenting below:

    # 1. Run the standard optimization and visualization loop
    run_active_learning()

    # 2. Run the ablation study to see how the latest point shifted the model
    # run_sensitivity_analysis()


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
    (-15, 12),  # Run N-3 (Up and Left)
    (20, 10),  # Run N-2 (Up and Right)
    (-20, -15),  # Run N-1 (Down and Left)
    (0, 15),  # Run N (Straight Up)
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

# ==========================================================
# === CONSOLE OUTPUT: LOOCV PREDICTIONS VS ACTUAL (LATEST 4) ===
# ==========================================================
print("\n" + "=" * 60)
print("=== LOOCV PREDICTIONS VS ACTUAL (LATEST 4 GROWTHS) ===")
print("=" * 60)

for i in range(len(y) - 4, len(y)):
    run_number = i + 1
    predicted = y_pred_cv[i]
    actual = y[i]
    error = abs(predicted - actual)

    print(f"Run {run_number}:")
    print(f"   -> Predicted Score: {predicted:.1f}")
    print(f"   -> Actual Score:    {actual:.1f}")
    print(f"   -> Absolute Error:  {error:.1f}\n")

print("=" * 60 + "\n")

plt.show()
