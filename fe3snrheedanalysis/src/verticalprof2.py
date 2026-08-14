import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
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


BASE_DIAG = PROJECT_ROOT / "reports" / "figures" / "vertical_profiles"
VERSION = get_next_v(BASE_DIAG)

RUN_DIAG_DIR = BASE_DIAG / VERSION
RUN_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "vertical_profiles" / VERSION

for d in [RUN_DIAG_DIR, RUN_OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "mbe"

# --- CONFIGURATION ---
CROP_BOTTOM = 950


def process_vertical_streak(img_path):
    img_raw = cv2.imread(str(img_path), 0)
    if img_raw is None:
        return None

    img = cv2.resize(img_raw, (1024, 1024))

    # 1. FIND THE CENTRAL STREAK
    h_profile = np.mean(img[450:574, :], axis=0)
    smoothed_h = savgol_filter(h_profile, 21, 3)

    peaks, _ = find_peaks(smoothed_h, prominence=10, distance=50)
    if len(peaks) == 0:
        return None

    center_area_peaks = [p for p in peaks if 350 < p < 674]
    if not center_area_peaks:
        center_area_peaks = peaks
    cx = max(center_area_peaks, key=lambda p: smoothed_h[p])

    # 2. EXTRACT THE FULL LINE TO FIND THE EDGE
    center_line = img[0:CROP_BOTTOM, cx - 1 : cx + 2]
    v_profile = np.mean(center_line, axis=1)
    smoothed_v = savgol_filter(v_profile, 11, 3)

    # 3. ESTABLISH THE PURE VOID BASELINE
    void_baseline = np.mean(smoothed_v[0:20])

    # 4. FIND WHERE THE BLACK AREA STOPS
    edge_pixels = np.where(smoothed_v > (void_baseline + 5))[0]
    start_y = edge_pixels[0] if len(edge_pixels) > 0 else 50
    start_y = min(max(start_y, 10), 400)

    # 5. CROP AND NORMALIZE
    cropped_streak = smoothed_v[start_y:CROP_BOTTOM]

    peak_val = np.max(cropped_streak) - void_baseline
    if peak_val == 0:
        peak_val = 1

    norm_profile = (cropped_streak - void_baseline) / peak_val
    y_pixels = np.arange(start_y, CROP_BOTTOM)

    # 6. CALCULATE OVERALL VARIANCE
    # Just the statistical variance of the normalized curve
    curve_variance = round(np.var(norm_profile), 4) if len(norm_profile) > 0 else np.nan

    # 7. DIAGNOSTIC PLOTTING
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1]}
    )

    ax1.imshow(img, cmap="gray")
    ax1.plot(
        [cx, cx], [start_y, CROP_BOTTOM], color="yellow", lw=3, label="Extracted Line"
    )
    ax1.axhline(
        start_y,
        color="lime",
        linestyle="-",
        alpha=0.8,
        label=f"Data Start (Px {start_y})",
    )
    ax1.set_title(f"Targeted Extraction: {img_path.name}")
    ax1.legend(loc="upper right")
    ax1.axis("off")

    # Display the Variance directly on the graph legend
    ax2.plot(
        y_pixels, norm_profile, color="blue", lw=2, label=f"Variance: {curve_variance}"
    )
    ax2.set_title(f"Void-Normalized Line Profile")
    ax2.set_xlabel("Vertical Pixel Position (Top -> Bottom)")
    ax2.set_ylabel("Normalized Intensity (0 to 1)")
    ax2.set_xlim(0, 1024)
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(RUN_DIAG_DIR / f"line_vprof_{img_path.stem}.svg", format="svg")
    plt.close()

    full_profile = np.full(1024, np.nan)
    full_profile[start_y:CROP_BOTTOM] = norm_profile

    return {
        "filename": img_path.name,
        "streak_center_x": cx,
        "data_start_y": start_y,
        "void_baseline_val": round(void_baseline, 2),
        "curve_variance": curve_variance,
        "profile_array": full_profile,
    }


def main():
    if not INPUT_DIR.exists():
        print(f"Error: Could not find input directory at {INPUT_DIR}")
        return

    print(f"Starting Variance Extraction v{VERSION}...")
    files = sorted(
        [
            f
            for f in INPUT_DIR.iterdir()
            if f.suffix.lower() in [".png", ".jpg"] and not f.name.endswith(".3.png")
        ]
    )

    results = []
    profile_matrix = {}

    for f in files:
        res = process_vertical_streak(f)
        if res:
            results.append({k: v for k, v in res.items() if k != "profile_array"})
            profile_matrix[f.name] = res["profile_array"]
            print(f"  [OK] Processed {f.name}")

    if results:
        # Save the primary variance report
        pd.DataFrame(results).to_csv(
            RUN_OUTPUT_DIR / f"streak_variance_report_{VERSION}.csv", index=False
        )

        # Save the raw data curves
        df_profiles = pd.DataFrame(profile_matrix)
        df_profiles.index.name = "Pixel_Y"
        df_profiles.to_csv(RUN_OUTPUT_DIR / f"normalized_line_curves_{VERSION}.csv")

        print(f"\nSuccess! Run {VERSION} completed.")
        print(
            f"Variance Report saved to: {RUN_OUTPUT_DIR / f'streak_variance_report_{VERSION}.csv'}"
        )
        print(f"Plots saved to: {RUN_DIAG_DIR}")


if __name__ == "__main__":
    main()


# import cv2
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy.signal import find_peaks, savgol_filter
# from pathlib import Path

# # --- DIRECTORY SETUP ---
# PROJECT_ROOT = Path(__file__).resolve().parents[2]

# if not (PROJECT_ROOT / "data").exists():
#     PROJECT_ROOT = Path.cwd()


# def get_next_v(path):
#     if not path.exists():
#         return "v1"
#     existing = [
#         int(d.name[1:])
#         for d in path.iterdir()
#         if d.is_dir() and d.name.startswith("v") and d.name[1:].isdigit()
#     ]
#     return f"v{max(existing, default=0) + 1}"


# BASE_DIAG = PROJECT_ROOT / "reports" / "figures" / "vertical_profiles"
# VERSION = get_next_v(BASE_DIAG)

# RUN_DIAG_DIR = BASE_DIAG / VERSION
# RUN_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "vertical_profiles" / VERSION

# for d in [RUN_DIAG_DIR, RUN_OUTPUT_DIR]:
#     d.mkdir(parents=True, exist_ok=True)
# INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "mbe"

# # --- CONFIGURATION ---
# CROP_BOTTOM = 950

# # --- FONT SETTINGS ---
# # Optional: Set the font to match the Helvetica/Arial styling discussed previously
# plt.rcParams["font.family"] = "sans-serif"
# plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
# plt.rcParams["font.size"] = 10


# def process_vertical_streak(img_path):
#     img_raw = cv2.imread(str(img_path), 0)
#     if img_raw is None:
#         return None

#     img = cv2.resize(img_raw, (1024, 1024))

#     # 1. FIND THE CENTRAL STREAK
#     h_profile = np.mean(img[450:574, :], axis=0)
#     smoothed_h = savgol_filter(h_profile, 21, 3)

#     peaks, _ = find_peaks(smoothed_h, prominence=10, distance=50)
#     if len(peaks) == 0:
#         return None

#     center_area_peaks = [p for p in peaks if 350 < p < 674]
#     if not center_area_peaks:
#         center_area_peaks = peaks
#     cx = max(center_area_peaks, key=lambda p: smoothed_h[p])

#     # 2. EXTRACT THE FULL LINE TO FIND THE EDGE
#     center_line = img[0:CROP_BOTTOM, cx - 1 : cx + 2]
#     v_profile = np.mean(center_line, axis=1)
#     smoothed_v = savgol_filter(v_profile, 11, 3)

#     # 3. ESTABLISH THE PURE VOID BASELINE
#     void_baseline = np.mean(smoothed_v[0:20])

#     # 4. FIND WHERE THE BLACK AREA STOPS
#     edge_pixels = np.where(smoothed_v > (void_baseline + 5))[0]
#     start_y = edge_pixels[0] if len(edge_pixels) > 0 else 50
#     start_y = min(max(start_y, 10), 400)

#     # 5. CROP AND NORMALIZE
#     cropped_streak = smoothed_v[start_y:CROP_BOTTOM]

#     peak_val = np.max(cropped_streak) - void_baseline
#     if peak_val == 0:
#         peak_val = 1

#     norm_profile = (cropped_streak - void_baseline) / peak_val
#     y_pixels = np.arange(start_y, CROP_BOTTOM)

#     # 6. CALCULATE OVERALL VARIANCE
#     curve_variance = round(np.var(norm_profile), 4) if len(norm_profile) > 0 else np.nan

#     # 7. DIAGNOSTIC PLOTTING (Modified for SVG and Single Graph)
#     # Changed from 1x2 grid to a single 1x1 plot
#     fig, ax = plt.subplots(figsize=(7, 5))

#     # Plot the profile directly on the single axis
#     ax.plot(
#         y_pixels,
#         norm_profile,
#         color="#004c99",
#         lw=2,
#         label=f"Variance: {curve_variance}",
#     )
#     ax.set_title(f"Void-Normalized Line Profile ({img_path.name})", fontweight="bold")
#     ax.set_xlabel("Vertical Pixel Position (Top -> Bottom)", fontweight="bold")
#     ax.set_ylabel("Normalized Intensity (0 to 1)", fontweight="bold")
#     ax.set_xlim(0, 1024)
#     ax.set_ylim(-0.05, 1.05)
#     ax.grid(True, linestyle="--", alpha=0.5)
#     ax.legend(loc="upper right", frameon=True)

#     plt.tight_layout()

#     # Save explicitly as an SVG file
#     svg_filename = RUN_DIAG_DIR / f"line_vprof_{img_path.stem}.svg"
#     plt.savefig(svg_filename, format="svg", bbox_inches="tight", transparent=True)
#     plt.close()

#     full_profile = np.full(1024, np.nan)
#     full_profile[start_y:CROP_BOTTOM] = norm_profile

#     return {
#         "filename": img_path.name,
#         "streak_center_x": cx,
#         "data_start_y": start_y,
#         "void_baseline_val": round(void_baseline, 2),
#         "curve_variance": curve_variance,
#         "profile_array": full_profile,
#     }


# def main():
#     if not INPUT_DIR.exists():
#         print(f"Error: Could not find input directory at {INPUT_DIR}")
#         return

#     print(f"Starting Variance Extraction v{VERSION}...")
#     files = sorted(
#         [
#             f
#             for f in INPUT_DIR.iterdir()
#             if f.suffix.lower() in [".png", ".jpg"] and not f.name.endswith(".3.png")
#         ]
#     )

#     results = []
#     profile_matrix = {}

#     for f in files:
#         res = process_vertical_streak(f)
#         if res:
#             results.append({k: v for k, v in res.items() if k != "profile_array"})
#             profile_matrix[f.name] = res["profile_array"]
#             print(f"  [OK] Processed {f.name}")

#     if results:
#         pd.DataFrame(results).to_csv(
#             RUN_OUTPUT_DIR / f"streak_variance_report_{VERSION}.csv", index=False
#         )

#         df_profiles = pd.DataFrame(profile_matrix)
#         df_profiles.index.name = "Pixel_Y"
#         df_profiles.to_csv(RUN_OUTPUT_DIR / f"normalized_line_curves_{VERSION}.csv")

#         print(f"\nSuccess! Run {VERSION} completed.")
#         print(
#             f"Variance Report saved to: {RUN_OUTPUT_DIR / f'streak_variance_report_{VERSION}.csv'}"
#         )
#         print(f"SVG Plots saved to: {RUN_DIAG_DIR}")


# if __name__ == "__main__":
#     main()
