import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit
from pathlib import Path

# --- DIRECTORY SETUP ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = Path.cwd()


def get_next_v(path):
    if not path.exists():
        return "v1"
    existing = [
        int(d.name[1:])
        for d in path.iterdir()
        if d.is_dir() and d.name.startswith("v") and d.name[1:].isdigit()
    ]
    return f"v{max(existing, default=0) + 1}"


BASE_DIAG = PROJECT_ROOT / "reports" / "figures" / "substrate_diagnostics"
VERSION = get_next_v(BASE_DIAG)

RUN_DIAG_DIR = BASE_DIAG / VERSION
RUN_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "substrate" / VERSION

for d in [RUN_DIAG_DIR, RUN_OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "mbesubstrate"


# --- PHYSICS MODELS ---
def lorentzian(x, amp, ctr, hwhm, m, c):
    return (amp * hwhm**2 / ((x - ctr) ** 2 + hwhm**2)) + (m * x + c)


def double_lorentzian(x, a1, c1, w1, a2, c2, w2, m, c):
    return (
        (a1 * w1**2 / ((x - c1) ** 2 + w1**2))
        + (a2 * w2**2 / ((x - c2) ** 2 + w2**2))
        + (m * x + c)
    )


def process_substrate(img_path):
    img_raw = cv2.imread(str(img_path), 0)
    if img_raw is None:
        return None

    img = cv2.resize(img_raw, (1024, 1024))
    profile = np.mean(img[480:540, :], axis=0)

    smoothed = savgol_filter(profile, 11, 3)
    x = np.arange(1024)

    peaks, _ = find_peaks(smoothed, prominence=8, distance=100)
    if len(peaks) < 3:
        return None

    best_peaks = sorted(peaks[np.argsort(smoothed[peaks])[-3:]])
    center_idx_val = np.argmin(np.abs(np.array(best_peaks) - 512))

    res = {
        "filename": img_path.name,
        "version": VERSION,
        "is_saturated": False,
        "center_model": "Singlet",
    }
    plot_fits = []

    for i, p_loc in enumerate(best_peaks):
        # THE FIX: Dynamic Window Sizing
        # 140 for the wide central doublet, 80 for the regular side singlets
        win = 140 if i == center_idx_val else 80

        mask = (x >= p_loc - win) & (x <= p_loc + win)
        x_loc = x[mask]

        y_loc_smooth = smoothed[mask]
        y_loc_raw = profile[mask]

        valid_mask = y_loc_smooth > 0.5
        if not np.any(valid_mask):
            continue
        x_val = x_loc[valid_mask]
        y_val_smooth = y_loc_smooth[valid_mask]
        y_val_raw = y_loc_raw[valid_mask]

        if np.max(y_val_raw) >= 253:
            res["is_saturated"] = True

        m_guess = (y_val_smooth[-1] - y_val_smooth[0]) / (x_val[-1] - x_val[0] + 1e-6)
        c_guess = np.min(y_val_smooth)

        # Statistical Weighting to preserve tip height
        peak_threshold = c_guess + (np.max(y_val_raw) - c_guess) * 0.80
        fit_weights = np.where(y_val_raw > peak_threshold, 0.2, 1.0)

        try:
            if i == center_idx_val:
                # --- ADAPTIVE HYBRID LOGIC ---
                sub_peaks, _ = find_peaks(y_val_smooth, prominence=2, distance=5)
                is_doublet = False

                if len(sub_peaks) >= 2:
                    p1, p2 = sub_peaks[0], sub_peaks[-1]
                    valley_min = np.min(y_val_smooth[p1 : p2 + 1])
                    peak_max = max(y_val_smooth[p1], y_val_smooth[p2])
                    dip_ratio = (peak_max - valley_min) / (peak_max - c_guess + 1e-6)

                    if dip_ratio > 0.15:
                        is_doublet = True

                if is_doublet:
                    res["center_model"] = "Doublet (Lorentz)"
                    c1_g, c2_g = x_val[sub_peaks[0]], x_val[sub_peaks[-1]]

                    a1_g = y_val_raw[sub_peaks[0]] - c_guess
                    a2_g = y_val_raw[sub_peaks[-1]] - c_guess

                    p0 = [a1_g, c1_g, 15, a2_g, c2_g, 15, m_guess, c_guess]
                    # THE FIX: Increased max width boundary from 60 to 80 to let tails stretch further down
                    bounds = (
                        [0, 0, 0.1, 0, 0, 0.1, -np.inf, -np.inf],
                        [np.inf, 1024, 80, np.inf, 1024, 80, np.inf, np.inf],
                    )

                    popt, _ = curve_fit(
                        double_lorentzian,
                        x_val,
                        y_val_raw,
                        p0=p0,
                        bounds=bounds,
                        sigma=fit_weights,
                        absolute_sigma=False,
                        maxfev=5000,
                    )

                    dist = abs(popt[1] - popt[4])
                    avg_w = abs(popt[2]) + abs(popt[5])
                    res["fwhm_C"] = round(dist + avg_w, 2)
                    res["pos_C"] = round((popt[1] + popt[4]) / 2, 2)
                    plot_fits.append((x_val, double_lorentzian(x_val, *popt), "green"))

                else:
                    res["center_model"] = "Singlet (Lorentz)"
                    amp_g = np.max(y_val_raw) - c_guess
                    p0 = [amp_g, p_loc, 15, m_guess, c_guess]
                    bounds = (
                        [0, 0, 0.1, -np.inf, -np.inf],
                        [np.inf, 1024, 150, np.inf, np.inf],
                    )

                    popt, _ = curve_fit(
                        lorentzian,
                        x_val,
                        y_val_raw,
                        p0=p0,
                        bounds=bounds,
                        sigma=fit_weights,
                        absolute_sigma=False,
                        maxfev=5000,
                    )
                    res["fwhm_C"] = round(abs(popt[2] * 2), 2)
                    res["pos_C"] = round(popt[1], 2)
                    plot_fits.append((x_val, lorentzian(x_val, *popt), "green"))

            else:
                # --- STANDARD SINGLET FOR SIDE PEAKS ---
                amp_g = np.max(y_val_raw) - c_guess
                p0 = [amp_g, p_loc, 10, m_guess, c_guess]
                bounds = (
                    [0, 0, 0.1, -np.inf, -np.inf],
                    [np.inf, 1024, 100, np.inf, np.inf],
                )

                popt, _ = curve_fit(
                    lorentzian,
                    x_val,
                    y_val_raw,
                    p0=p0,
                    bounds=bounds,
                    sigma=fit_weights,
                    absolute_sigma=False,
                    maxfev=5000,
                )

                label = "L" if i < center_idx_val else "R"
                res[f"fwhm_{label}"] = round(abs(popt[2] * 2), 2)
                res[f"pos_{label}"] = round(popt[1], 2)

                plot_fits.append((x_val, lorentzian(x_val, *popt), "red"))

        except RuntimeError:
            continue

    # Diagnostic Plotting
    plt.figure(figsize=(10, 5))
    plt.plot(x, profile, color="lightgray", alpha=0.5, label="Raw Profile")
    plt.plot(x, smoothed, color="gray", alpha=0.7, label="Smoothed")
    for xf, yf, clr in plot_fits:
        plt.plot(xf, yf, color=clr, lw=2.5)

    sat_text = " [SATURATED]" if res["is_saturated"] else ""
    plt.title(
        f"Substrate {VERSION}: {img_path.name}{sat_text} | Model: {res['center_model']} | FWHM: {res.get('fwhm_C', 'fail')}"
    )
    plt.savefig(RUN_DIAG_DIR / f"diag_{img_path.name}")
    plt.close()

    return res


def main():
    if not INPUT_DIR.exists():
        print(f"Error: Could not find input directory at {INPUT_DIR}")
        return

    files = sorted(
        [f for f in INPUT_DIR.iterdir() if f.suffix.lower() in [".png", ".jpg"]]
    )
    results = [
        res
        for f in files
        if (f.name.endswith(".3.jpg") or f.name.endswith(".3.png"))
        and (res := process_substrate(f))
    ]

    if results:
        pd.DataFrame(results).to_csv(
            RUN_OUTPUT_DIR / f"substrate_report_{VERSION}.csv", index=False
        )
        print(f"Success! Run {VERSION} completed. Plots saved to: {RUN_DIAG_DIR}")


if __name__ == "__main__":
    main()
