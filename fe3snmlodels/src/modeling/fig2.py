import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import norm
import matplotlib.patheffects as pe
from scipy.ndimage import gaussian_filter
from pathlib import Path

# --- 1. DIRECTORY & DATA SETUP ---
try:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
except NameError:
    PROJECT_ROOT = Path.cwd()

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "active_learning_data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SAVE_PATH = REPORTS_DIR / "panel_c_blue_red_mint_nojitter.svg"

# Load REAL lab data
if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_FILE}. Please run activefeatures.py first."
    )

df = pd.read_csv(DATA_FILE)

# Utilize all 21 historical growths by filling missing measurements with column means
features = ["flux_ratio", "filamentpower", "Sub_RHEED_Master"]
target = "Score_Holistic"

df_filled = df.copy()
for col in features + [target]:
    if col in df_filled.columns:
        df_filled[col] = df_filled[col].fillna(df_filled[col].mean())

X_train = df_filled[features].values
y_train = df_filled[target].values

best_f = np.max(y_train)
best_rheed = df_filled["Sub_RHEED_Master"].max()

# --- 2. PRX GLOBAL FONT SETTINGS ---
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
plt.rcParams["font.size"] = 7

# --- FIXED AXES LIMITS TO PREVENT CUTOFF ---
# Expanded the grid limits by ~5% to ensure white dots sit fully inside the panel
FR_MIN, FR_MAX = 0.42, 1.34
P_MIN, P_MAX = 3.06, 4.75

# --- 3. TRAIN THE SURROGATE MODEL ---
rf = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
rf.fit(X_train, y_train)

# --- 4. CREATE THE 2D SEARCH GRID ---
fr_vals = np.linspace(FR_MIN, FR_MAX, 300)
p_vals = np.linspace(P_MIN, P_MAX, 300)
FR, P = np.meshgrid(fr_vals, p_vals)

grid_points = np.c_[FR.ravel(), P.ravel(), np.full(FR.size, best_rheed)]

# --- 5. CALCULATE EXPECTED IMPROVEMENT (EI) ---
tree_preds = np.array([tree.predict(grid_points) for tree in rf.estimators_])
mu = np.mean(tree_preds, axis=0)
sigma = np.std(tree_preds, axis=0)

with np.errstate(divide="ignore", invalid="ignore"):
    imp = mu - best_f
    Z = imp / sigma
    ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma == 0.0] = 0.0

EI_grid = ei.reshape(FR.shape)

# Apply Gaussian Filter for the soft, organic, flowing look
EI_grid_smooth = gaussian_filter(EI_grid, sigma=6)

# Find ONLY the Expected Improvement Target
idx_ei = np.unravel_index(np.argmax(EI_grid_smooth), EI_grid_smooth.shape)
target_ei_fr, target_ei_p = FR[idx_ei], P[idx_ei]

# --- 6. COLOR PALETTE: CLEAN BLUE-TO-RED ---
burd_colors = ["#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#B2182B"]
prx_burd_palette = LinearSegmentedColormap.from_list("PRX_BuRd", burd_colors)

# --- 7. PLOTTING ---
fig, ax = plt.subplots(figsize=(86 / 25.4, 70 / 25.4))

# Plot the seamless, gapless rasterized background
cp = ax.pcolormesh(
    FR,
    P,
    EI_grid_smooth,
    cmap=prx_burd_palette,
    shading="gouraud",
    rasterized=True,
    alpha=0.95,
)

cbar = plt.colorbar(cp, ax=ax)
cbar.set_label("Expected Improvement (Acquisition Value)", rotation=270, labelpad=10)
cbar.solids.set_edgecolor("face")

# --- THE FIX: JITTER REMOVED ---
# Coordinates plot exactly where they were measured
ax.scatter(
    df_filled["flux_ratio"],
    df_filled["filamentpower"],
    c="#FFFFFF",
    edgecolors="black",  # Crisp black outline
    linewidth=0.8,
    s=30,
    label="Historical Growths",
    zorder=2,
)

# Overlay Target: Expected Improvement
ax.scatter(
    target_ei_fr,
    target_ei_p,
    c="#FFD700",
    edgecolors="black",
    marker="*",
    s=120,
    label="Proposed Growth Target",
    zorder=3,
    path_effects=[pe.withStroke(linewidth=0.8, foreground="black")],
)

ax.set_xlabel("Flux Ratio (Fe/Sn)")
ax.set_ylabel("Filament Power (W)")
ax.set_xlim(FR_MIN, FR_MAX)
ax.set_ylim(P_MIN, P_MAX)

# Legend formatting
ax.legend(
    loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=6
)
plt.tight_layout()

# Save to Repository
plt.savefig(SAVE_PATH, format="svg", transparent=True, bbox_inches="tight", dpi=600)
print(f"Panel C Blue/Red (Exact Coordinates) successfully saved to: {SAVE_PATH}")
plt.show()
