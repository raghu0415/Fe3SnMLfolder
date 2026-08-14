import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit

# --- CONFIGURATION ---
INPUT_DIR = "data/raw/mbe"
OUTPUT_DIR = "growth_analysis_fixed"
DIAG_DIR = os.path.join(OUTPUT_DIR, "diagnostics")

# Physics window overrides to fix the guessing issues in 19, 25, 26, 28
OVERRIDES = {
    "19.1.png": [(280, 360), (360, 500), (500, 600)],
    "25.1.png": [(300, 370), (370, 490), (490, 600)],
    "26.1.png": [(300, 400), (400, 500), (500, 600)],
    "28.1.png": [(300, 400), (400, 500), (500, 600)],
}
DEFAULT_ZONES = [(200, 400), (400, 580), (580, 800)]


def quadratic_model(x, a, b, c):
    return a * x**2 + b * x + c


def lorentzian(x, amp, ctr, hwhm):
    return amp * hwhm**2 / ((x - ctr) ** 2 + hwhm**2)


def run_fixed_analysis():
    os.makedirs(DIAG_DIR, exist_ok=True)
    files = sorted(
        [
            f
            for f in os.listdir(INPUT_DIR)
            if f.lower().endswith(".png") and not f.endswith(".3.png")
        ]
    )

    results = []
    for fname in files:
        img_raw = cv2.imread(os.path.join(INPUT_DIR, fname), 0)
        if img_raw is None:
            continue

        img = cv2.resize(img_raw, (1024, 1024))
        profile = np.mean(img[500:520, :], axis=0)
        x_full = np.arange(1024)

        zones = OVERRIDES.get(fname, DEFAULT_ZONES)
        crop_start, crop_end = 150, 850
        x = x_full[crop_start:crop_end]
        y = profile[crop_start:crop_end]
        smoothed = savgol_filter(y, 11, 3)

        # 1. FIXED BACKGROUND: Anchor to the 5th percentile floor
        bg_idx = np.linspace(0, len(x) - 1, 15, dtype=int)
        bg_samples = [
            np.percentile(smoothed[max(0, i - 20) : min(len(x), i + 20)], 5)
            for i in bg_idx
        ]
        try:
            popt_bg, _ = curve_fit(quadratic_model, x[bg_idx], bg_samples)
            # Subtracting an extra 5 units to ensure peak bases are preserved
            full_bg = quadratic_model(x, *popt_bg) - 5
        except:
            full_bg = np.full_like(x, np.min(smoothed))

        flat_data = smoothed - full_bg
        flat_data[flat_data < 0] = 0

        # 2. INDEPENDENT FITTING: Fit each zone in a separate optimization loop
        res = {"filename": fname, "amp_L": 0, "amp_C": 0, "amp_R": 0}
        visual_fit = np.zeros_like(x, dtype=float)

        for i, (z_min, z_max) in enumerate(zones):
            mask = (x >= z_min) & (x <= z_max)
            zx, zy = x[mask], flat_data[mask]
            if len(zy) < 5:
                continue

            # Independent Peak Detection
            p, _ = find_peaks(zy, prominence=0.2)
            p_loc = zx[p[np.argmax(zy[p])]] if len(p) > 0 else zx[np.argmax(zy)]

            try:
                # Independent Lorentzian call prevents competition with center peak
                popt, _ = curve_fit(lorentzian, zx, zy, p0=[np.max(zy), p_loc, 15])
                visual_fit[mask] = lorentzian(zx, *popt)
                res[f"amp_{['L', 'C', 'R'][i]}"] = round(popt[0], 2)
            except:
                continue

        # 3. DIAGNOSTIC GENERATION
        plt.figure(figsize=(10, 6))
        plt.subplot(2, 1, 1)
        plt.plot(x, smoothed, color="gray", alpha=0.5, label="Raw")
        plt.plot(x, full_bg, "r--", label="Lowered Baseline")
        plt.title(f"Corrected Subtraction: {fname}")

        plt.subplot(2, 1, 2)
        plt.plot(x, flat_data, color="black", alpha=0.3)
        plt.plot(x, visual_fit, color="lime", lw=2, label="Independent Fits")
        plt.title(
            f"Oscillation Capture (Ratio: {round(res['amp_C'] / (res['amp_R'] + 1e-6), 2)})"
        )

        plt.tight_layout()
        plt.savefig(os.path.join(DIAG_DIR, f"fixed_{fname}.jpg"))
        plt.close()
        results.append(res)
        print(f"Processed {fname}")

    pd.DataFrame(results).to_csv(
        os.path.join(OUTPUT_DIR, "growth_data.csv"), index=False
    )


if __name__ == "__main__":
    run_fixed_analysis()
