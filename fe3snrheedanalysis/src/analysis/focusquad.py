import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit

# --- CONFIGURATION ---
INPUT_DIR = "data/raw/mbe_growth"
OUTPUT_DIR = "data/processed/physics_analysis/growth"
DIAG_DIR = os.path.join(OUTPUT_DIR, "diagnostics")

# Focus window to ignore detector edges and higher-order noise
X_START, X_END = 200, 800


def quadratic_model(x, a, b, c):
    return a * x**2 + b * x + c


def lorentzian(x, amp, ctr, hwhm):
    return amp * hwhm**2 / ((x - ctr) ** 2 + hwhm**2)


def process_growth_focused(path):
    img_raw = cv2.imread(path, 0)
    if img_raw is None:
        return None
    img = cv2.resize(img_raw, (1024, 1024))
    filename = os.path.basename(path)

    # 1. Profile & Crop
    profile_full = np.mean(img[500:520, :], axis=0)
    x_full = np.arange(1024)

    x = x_full[X_START:X_END]
    y = profile_full[X_START:X_END]
    smoothed = savgol_filter(y, 11, 3)

    # 2. Global Quadratic Subtraction (On Cropped Data Only)
    # We sample the lower 5% of the data to find the baseline
    bg_indices = np.linspace(0, len(x) - 1, 20, dtype=int)
    bg_samples = [
        np.percentile(smoothed[max(0, i - 20) : min(len(x), i + 20)], 5)
        for i in bg_indices
    ]

    try:
        popt_bg, _ = curve_fit(quadratic_model, x[bg_indices], bg_samples)
        full_bg = quadratic_model(x, *popt_bg) - 2  # Shift down to avoid clipping peaks
    except:
        full_bg = np.full_like(x, np.min(smoothed))

    flat_data = smoothed - full_bg
    flat_data[flat_data < 0] = 0

    # 3. Zonal Peak Search (Center-Relative)
    # We define zones within the 200-800 window
    zones = [(200, 400), (400, 580), (580, 800)]
    best_peaks = []
    for z_min, z_max in zones:
        mask = (x >= z_min) & (x <= z_max)
        zone_data = flat_data[mask]
        if len(zone_data) == 0:
            continue

        p, _ = find_peaks(zone_data, prominence=0.5)
        if len(p) > 0:
            best_peaks.append(x[mask][p[np.argmax(zone_data[p])]])
        else:
            best_peaks.append(x[mask][np.argmax(zone_data)])

    # 4. Lorentzian Fitting
    visual_fit = np.zeros_like(x, dtype=float)
    res = {
        "filename": filename,
        "fwhm_L": 0.0,
        "fwhm_C": 0.0,
        "fwhm_R": 0.0,
        "amp_L": 0.0,
        "amp_C": 0.0,
        "amp_R": 0.0,
    }

    for i, p_loc in enumerate(best_peaks):
        win = 65
        idx = np.where((x >= p_loc - win) & (x <= p_loc + win))[0]
        if len(idx) < 10:
            continue

        try:
            p0 = [np.max(flat_data[idx]), p_loc, 10]
            popt, _ = curve_fit(lorentzian, x[idx], flat_data[idx], p0=p0)

            # Record fit & metrics
            visual_fit += lorentzian(x, *popt)
            suffix = ["L", "C", "R"][i]
            res[f"fwhm_{suffix}"] = round(abs(popt[2] * 2), 2)
            res[f"amp_{suffix}"] = round(popt[0], 2)
        except:
            continue

    # 5. Diagnostic Visualization
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    ax1.plot(x, smoothed, color="gray", alpha=0.5, label="Cropped Raw")
    ax1.plot(x, full_bg, color="red", ls="--", label="Global Quadratic BG")
    ax1.set_title(f"Cropped BG Subtraction: {filename}")
    ax1.legend()

    ax2.plot(x, flat_data, color="black", alpha=0.3, label="BG-Subtracted")
    ax2.plot(x, visual_fit, color="lime", lw=2, label="Triple Lorentzian Fit")
    ax2.set_title(
        f"Oscillation Analysis (Amp_C/Amp_R: {round(res['amp_C'] / max(res['amp_R'], 1), 2)})"
    )
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(DIAG_DIR, f"focus_quad_{filename}.jpg"))
    plt.close()

    return res


if __name__ == "__main__":
    os.makedirs(DIAG_DIR, exist_ok=True)
    all_files = sorted(
        [
            f
            for f in os.listdir(INPUT_DIR)
            if f.lower().endswith(".png") and not f.endswith(".3.png")
        ]
    )

    results = [process_growth_focused(os.path.join(INPUT_DIR, f)) for f in all_files]
    df = pd.DataFrame([r for r in results if r])

    # Calculate Oscillation Intensity Ratio
    df["osc_intensity"] = df["amp_C"] / ((df["amp_L"] + df["amp_R"]) / 2)
    df.to_csv(os.path.join(OUTPUT_DIR, "mbe_focused_oscillations.csv"), index=False)
