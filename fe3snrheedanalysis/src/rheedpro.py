# import os
# import cv2
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy.signal import find_peaks, savgol_filter
# from scipy.ndimage import minimum_filter1d, maximum_filter1d, uniform_filter1d
# from scipy.optimize import curve_fit
# from pathlib import Path


# def get_next_version(base_path, prefix="v"):
#     """Scans the directory for folders like v1, v2 and returns the next version string."""
#     if not base_path.exists():
#         return f"{prefix}1"

#     existing_versions = []
#     for d in base_path.iterdir():
#         if d.is_dir() and d.name.startswith(prefix):
#             try:
#                 version_num = int(d.name.replace(prefix, ""))
#                 existing_versions.append(version_num)
#             except ValueError:
#                 continue

#     next_num = max(existing_versions, default=0) + 1
#     return f"{prefix}{next_num}"


# # --- DIRECTORY SETUP ---
# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# BASE_OUTPUT = PROJECT_ROOT / "data" / "processed" / "rheed_analysis"
# BASE_DIAG = PROJECT_ROOT / "reports" / "figures" / "rheed_diagnostics"

# # Automatically determine version (e.g., v1, v2, v3...)
# VERSION = get_next_version(BASE_DIAG)

# RUN_OUTPUT_DIR = BASE_OUTPUT / VERSION
# RUN_DIAG_DIR = BASE_DIAG / VERSION

# RUN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# RUN_DIAG_DIR.mkdir(parents=True, exist_ok=True)

# INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "mbe"


# # --- PHYSICS MODELS ---
# def lorentzian(x, amp, ctr, hwhm):
#     return amp * hwhm**2 / ((x - ctr) ** 2 + hwhm**2)


# def extract_fwhm(img_path):
#     img_raw = cv2.imread(str(img_path), 0)
#     if img_raw is None:
#         return None

#     img = cv2.resize(img_raw, (1024, 1024))

#     # Analyze the central horizontal belt where streaks are sharpest
#     profile = np.mean(img[450:574, :], axis=0)
#     x = np.arange(len(profile))
#     smoothed = savgol_filter(profile, 15, 3)

#     # 1. MORPHOLOGICAL BACKGROUND (The "v2" Improvement)
#     # This creates a baseline that follows the curve of the phosphor screen
#     bg_size = 150
#     bg = uniform_filter1d(
#         maximum_filter1d(minimum_filter1d(smoothed, size=bg_size), size=bg_size),
#         size=bg_size,
#     )
#     flat_profile = np.clip(smoothed - bg, 0, None)

#     # 2. INTENSITY-BASED PEAK SELECTION
#     # Find all peaks, then pick the brightest one in the center as the 0-order streak
#     peaks, _ = find_peaks(
#         flat_profile, prominence=np.max(flat_profile) * 0.1, distance=40
#     )
#     if len(peaks) < 3:
#         return None

#     # Find the peak closest to image center that is also a local maximum in intensity
#     center_area = [p for p in peaks if 350 < p < 674]
#     if not center_area:
#         center_area = peaks

#     c_pixel = max(center_area, key=lambda p: flat_profile[p])
#     c_idx = np.where(peaks == c_pixel)[0][0]

#     # Grab the triplets (L, C, R)
#     if c_idx == 0 or c_idx == len(peaks) - 1:
#         return None
#     target_peaks = {"L": peaks[c_idx - 1], "C": peaks[c_idx], "R": peaks[c_idx + 1]}

#     results = {"filename": img_path.name, "version": VERSION}
#     visual_fits = {}

#     # 3. LOCALIZED FITTING
#     for label, peak_loc in target_peaks.items():
#         # Window of 60px around the peak for fitting
#         mask = (x >= peak_loc - 60) & (x <= peak_loc + 60)
#         try:
#             popt, _ = curve_fit(
#                 lorentzian,
#                 x[mask],
#                 flat_profile[mask],
#                 p0=[flat_profile[peak_loc], peak_loc, 10],
#             )

#             results[f"pos_{label}"] = round(popt[1], 2)
#             results[f"fwhm_{label}"] = round(abs(popt[2] * 2), 2)
#             results[f"amp_{label}"] = round(popt[0], 2)
#             visual_fits[label] = (x[mask], lorentzian(x[mask], *popt))
#         except:
#             continue

#     # 4. DIAGNOSTIC PLOTTING
#     fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
#     fig.suptitle(f"Analysis {VERSION} - {img_path.name}", fontsize=14)

#     ax1.plot(x, profile, color="silver", label="Raw Data")
#     ax1.plot(x, bg, "r--", label="Estimated Background")
#     ax1.set_ylabel("Intensity (a.u.)")
#     ax1.legend()

#     ax2.plot(x, flat_profile, color="black", alpha=0.3, label="Subtracted")
#     colors = {"L": "crimson", "C": "green", "R": "royalblue"}
#     for lbl, (xf, yf) in visual_fits.items():
#         ax2.plot(
#             xf,
#             yf,
#             color=colors[lbl],
#             lw=2,
#             label=f"{lbl} (FWHM: {results.get(f'fwhm_{lbl}')})",
#         )

#     ax2.set_xlabel("Pixel Position")
#     ax2.legend()
#     plt.tight_layout()
#     plt.savefig(RUN_DIAG_DIR / f"fit_{img_path.name}")
#     plt.close()

#     return results


# def main():
#     print(f"Starting Analysis {VERSION}...")
#     image_files = sorted(
#         [
#             f
#             for f in INPUT_DIR.iterdir()
#             if f.suffix.lower() in [".png", ".jpg"] and not f.name.endswith(".3.png")
#         ]
#     )

#     final_data = []
#     for f in image_files:
#         res = extract_fwhm(f)
#         if res:
#             final_data.append(res)
#             print(f"  [OK] {f.name}")

#     if final_data:
#         df = pd.DataFrame(final_data)
#         df.to_csv(RUN_OUTPUT_DIR / f"results_{VERSION}.csv", index=False)
#         print(f"\nFinished! Version {VERSION} saved to:")
#         print(f"  Data: {RUN_OUTPUT_DIR}")
#         print(f"  Plots: {RUN_DIAG_DIR}")


# if __name__ == "__main__":
#     main()


import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import minimum_filter1d, maximum_filter1d, uniform_filter1d
from scipy.optimize import curve_fit
from pathlib import Path


def get_next_version(base_path, prefix="v"):
    """Scans the directory for folders like v1, v2 and returns the next version string."""
    if not base_path.exists():
        return f"{prefix}1"

    existing_versions = []
    for d in base_path.iterdir():
        if d.is_dir() and d.name.startswith(prefix):
            try:
                version_num = int(d.name.replace(prefix, ""))
                existing_versions.append(version_num)
            except ValueError:
                continue

    next_num = max(existing_versions, default=0) + 1
    return f"{prefix}{next_num}"


# --- DIRECTORY SETUP ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_OUTPUT = PROJECT_ROOT / "data" / "processed" / "rheed_analysis"
BASE_DIAG = PROJECT_ROOT / "reports" / "figures" / "rheed_diagnostics"

# Automatically determine version (e.g., v1, v2, v3...)
VERSION = get_next_version(BASE_DIAG)

RUN_OUTPUT_DIR = BASE_OUTPUT / VERSION
RUN_DIAG_DIR = BASE_DIAG / VERSION

RUN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_DIAG_DIR.mkdir(parents=True, exist_ok=True)

INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "mbe"


# --- PHYSICS MODELS ---
def lorentzian(x, amp, ctr, hwhm):
    return amp * hwhm**2 / ((x - ctr) ** 2 + hwhm**2)


def extract_fwhm(img_path):
    img_raw = cv2.imread(str(img_path), 0)
    if img_raw is None:
        return None

    img = cv2.resize(img_raw, (1024, 1024))

    # Analyze the central horizontal belt where streaks are sharpest
    profile = np.mean(img[450:574, :], axis=0)
    x = np.arange(len(profile))
    smoothed = savgol_filter(profile, 15, 3)

    # 1. MORPHOLOGICAL BACKGROUND (The "v2" Improvement)
    # This creates a baseline that follows the curve of the phosphor screen
    bg_size = 150
    bg = uniform_filter1d(
        maximum_filter1d(minimum_filter1d(smoothed, size=bg_size), size=bg_size),
        size=bg_size,
    )
    flat_profile = np.clip(smoothed - bg, 0, None)

    # 2. INTENSITY-BASED PEAK SELECTION
    # Find all peaks, then pick the brightest one in the center as the 0-order streak
    peaks, _ = find_peaks(
        flat_profile, prominence=np.max(flat_profile) * 0.1, distance=40
    )
    if len(peaks) < 3:
        return None

    # Find the peak closest to image center that is also a local maximum in intensity
    center_area = [p for p in peaks if 350 < p < 674]
    if not center_area:
        center_area = peaks

    c_pixel = max(center_area, key=lambda p: flat_profile[p])
    c_idx = np.where(peaks == c_pixel)[0][0]

    # Grab the triplets (L, C, R)
    if c_idx == 0 or c_idx == len(peaks) - 1:
        return None
    target_peaks = {"L": peaks[c_idx - 1], "C": peaks[c_idx], "R": peaks[c_idx + 1]}

    results = {"filename": img_path.name, "version": VERSION}
    visual_fits = {}

    # 3. LOCALIZED FITTING
    for label, peak_loc in target_peaks.items():
        # Window of 60px around the peak for fitting
        mask = (x >= peak_loc - 60) & (x <= peak_loc + 60)
        try:
            popt, _ = curve_fit(
                lorentzian,
                x[mask],
                flat_profile[mask],
                p0=[flat_profile[peak_loc], peak_loc, 10],
            )

            results[f"pos_{label}"] = round(popt[1], 2)
            results[f"fwhm_{label}"] = round(abs(popt[2] * 2), 2)
            results[f"amp_{label}"] = round(popt[0], 2)
            visual_fits[label] = (x[mask], lorentzian(x[mask], *popt))
        except:
            continue

    # 4. DIAGNOSTIC PLOTTING
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    fig.suptitle(f"Analysis {VERSION} - {img_path.name}", fontsize=14)

    ax1.plot(x, profile, color="silver", label="Raw Data")
    ax1.plot(x, bg, "r--", label="Estimated Background")
    ax1.set_ylabel("Intensity (a.u.)")
    ax1.legend()

    ax2.plot(x, flat_profile, color="black", alpha=0.3, label="Subtracted")
    colors = {"L": "crimson", "C": "green", "R": "royalblue"}
    for lbl, (xf, yf) in visual_fits.items():
        ax2.plot(
            xf,
            yf,
            color=colors[lbl],
            lw=2,
            label=f"{lbl} (FWHM: {results.get(f'fwhm_{lbl}')})",
        )

    ax2.set_xlabel("Pixel Position")
    ax2.legend()
    plt.tight_layout()

    # MODIFIED: Changed from .png to .svg, and used img_path.stem to remove the old extension
    plt.savefig(RUN_DIAG_DIR / f"fit_{img_path.stem}.svg", format="svg")
    plt.close()

    return results


def main():
    print(f"Starting Analysis {VERSION}...")
    image_files = sorted(
        [
            f
            for f in INPUT_DIR.iterdir()
            if f.suffix.lower() in [".png", ".jpg"] and not f.name.endswith(".3.png")
        ]
    )

    final_data = []
    for f in image_files:
        res = extract_fwhm(f)
        if res:
            final_data.append(res)
            print(f"  [OK] {f.name}")

    if final_data:
        df = pd.DataFrame(final_data)
        df.to_csv(RUN_OUTPUT_DIR / f"results_{VERSION}.csv", index=False)
        print(f"\nFinished! Version {VERSION} saved to:")
        print(f"  Data: {RUN_OUTPUT_DIR}")
        print(f"  Plots: {RUN_DIAG_DIR}")


if __name__ == "__main__":
    main()
