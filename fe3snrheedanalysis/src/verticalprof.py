import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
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
# Adjust these to cut out the top black space and bottom edge artifacts
CROP_TOP = 120  # Skips the first 120 pixels
CROP_BOTTOM = 950  # Skips anything after pixel 950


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

    # 2. IDENTIFY THE BOX EDGES
    search_radius = 90
    left_bound = max(0, cx - search_radius)
    right_bound = min(1024, cx + search_radius)

    left_valley = np.argmin(smoothed_h[left_bound:cx]) + left_bound
    right_valley = np.argmin(smoothed_h[cx:right_bound]) + cx

    if (cx - left_valley) < 10 or (right_valley - cx) < 10:
        left_valley, right_valley = cx - 40, cx + 40

    box_left = int(left_valley)
    box_right = int(right_valley)

    # 3. EXTRACT AND AVERAGE THE VERTICAL PROFILE (WITH Y-CROPPING)
    # We now only slice the rows between CROP_TOP and CROP_BOTTOM
    streak_box = img[CROP_TOP:CROP_BOTTOM, box_left:box_right]
    v_profile = np.mean(streak_box, axis=1)

    smoothed_v = savgol_filter(v_profile, 15, 3)

    # 4. NORMALIZATION
    baseline = np.min(smoothed_v)
    peak_val = np.max(smoothed_v) - baseline
    if peak_val == 0:
        peak_val = 1

    norm_profile = (smoothed_v - baseline) / peak_val

    # Create the correct Y-axis labels for the cropped range
    y_pixels = np.arange(CROP_TOP, CROP_BOTTOM)

    # 5. DIAGNOSTIC PLOTTING
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1]}
    )

    # Left Plot
    ax1.imshow(img, cmap="gray")
    # Draw the rectangle to match the cropped boundaries exactly
    rect = patches.Rectangle(
        (box_left, CROP_TOP),
        box_right - box_left,
        CROP_BOTTOM - CROP_TOP,
        linewidth=2,
        edgecolor="lime",
        facecolor="none",
    )
    ax1.add_patch(rect)
    # Draw horizontal red dashed lines to show the global crop zones
    ax1.axhline(CROP_TOP, color="red", linestyle=":", alpha=0.5)
    ax1.axhline(CROP_BOTTOM, color="red", linestyle=":", alpha=0.5)
    ax1.axvline(cx, color="red", linestyle="--", alpha=0.5)

    ax1.set_title(f"Streak Bounding Box (Cropped): {img_path.name}")
    ax1.axis("off")

    # Right Plot
    ax2.plot(y_pixels, norm_profile, color="blue", lw=2, label="Normalized Intensity")
    ax2.set_title(f"Vertical Intensity Profile")
    ax2.set_xlabel("Vertical Pixel Position (Top -> Bottom)")
    ax2.set_ylabel("Normalized Intensity (0 to 1)")

    # Lock the x-axis limits so all plots look consistent, even with the crop
    ax2.set_xlim(0, 1024)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(RUN_DIAG_DIR / f"vprof_{img_path.name}")
    plt.close()

    # Pad the profile with NaNs to keep the exported CSV shape consistent at 1024 rows
    full_profile = np.full(1024, np.nan)
    full_profile[CROP_TOP:CROP_BOTTOM] = norm_profile

    return {
        "filename": img_path.name,
        "box_left": box_left,
        "box_right": box_right,
        "streak_center_x": cx,
        "profile_array": full_profile,
    }


def main():
    if not INPUT_DIR.exists():
        print(f"Error: Could not find input directory at {INPUT_DIR}")
        return

    print(f"Starting Vertical Profile Extraction v{VERSION}...")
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
        pd.DataFrame(results).to_csv(
            RUN_OUTPUT_DIR / f"streak_metadata_{VERSION}.csv", index=False
        )

        df_profiles = pd.DataFrame(profile_matrix)
        df_profiles.index.name = "Pixel_Y"
        df_profiles.to_csv(RUN_OUTPUT_DIR / f"normalized_curves_{VERSION}.csv")

        print(f"\nSuccess! Run {VERSION} completed.")
        print(f"Curves saved to: {RUN_OUTPUT_DIR / f'normalized_curves_{VERSION}.csv'}")
        print(f"Plots saved to: {RUN_DIAG_DIR}")


if __name__ == "__main__":
    main()
