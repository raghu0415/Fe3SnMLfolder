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


BASE_DIAG = PROJECT_ROOT / "reports" / "figures" / "substrate_vertical_profiles"
VERSION = get_next_v(BASE_DIAG)

RUN_DIAG_DIR = BASE_DIAG / VERSION
RUN_OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "substrate_vertical_profiles" / VERSION
)

for d in [RUN_DIAG_DIR, RUN_OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "mbesubstrate"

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

    # 2. IDENTIFY THE BOX EDGES (The Valleys)
    search_radius = 90
    left_bound = max(0, cx - search_radius)
    right_bound = min(1024, cx + search_radius)

    left_valley = np.argmin(smoothed_h[left_bound:cx]) + left_bound
    right_valley = np.argmin(smoothed_h[cx:right_bound]) + cx

    if (cx - left_valley) < 10 or (right_valley - cx) < 10:
        left_valley, right_valley = cx - 40, cx + 40

    box_left = int(left_valley)
    box_right = int(right_valley)

    # 3. EXTRACT THE BOX & AVERAGE HORIZONTALLY
    streak_box = img[0:CROP_BOTTOM, box_left:box_right]
    v_profile = np.mean(streak_box, axis=1)
    smoothed_v = savgol_filter(v_profile, 11, 3)

    # 4. ESTABLISH THE PURE VOID BASELINE
    void_baseline = np.mean(smoothed_v[0:20])

    # 5. FIND WHERE THE BLACK AREA STOPS
    edge_pixels = np.where(smoothed_v > (void_baseline + 5))[0]
    start_y = edge_pixels[0] if len(edge_pixels) > 0 else 50
    start_y = min(max(start_y, 10), 400)

    # 6. CROP AND NORMALIZE
    cropped_streak = smoothed_v[start_y:CROP_BOTTOM]

    peak_val = np.max(cropped_streak) - void_baseline
    if peak_val == 0:
        peak_val = 1

    norm_profile = (cropped_streak - void_baseline) / peak_val
    y_pixels = np.arange(start_y, CROP_BOTTOM)

    # 7. CALCULATE OVERALL VARIANCE
    curve_variance = round(np.var(norm_profile), 4) if len(norm_profile) > 0 else np.nan

    # 8. DIAGNOSTIC PLOTTING
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1]}
    )

    ax1.imshow(img, cmap="gray")

    # Draw the Bounding Box instead of the line
    rect = patches.Rectangle(
        (box_left, start_y),
        box_right - box_left,
        CROP_BOTTOM - start_y,
        linewidth=2,
        edgecolor="lime",
        facecolor="none",
        label="Averaging Box",
    )
    ax1.add_patch(rect)
    ax1.axhline(
        start_y,
        color="cyan",
        linestyle="-",
        alpha=0.8,
        label=f"Data Start (Px {start_y})",
    )

    ax1.set_title(f"Boxed Substrate Extraction: {img_path.name}")
    ax1.legend(loc="upper right")
    ax1.axis("off")

    ax2.plot(
        y_pixels, norm_profile, color="blue", lw=2, label=f"Variance: {curve_variance}"
    )
    ax2.set_title(f"Void-Normalized Boxed Profile")
    ax2.set_xlabel("Vertical Pixel Position (Top -> Bottom)")
    ax2.set_ylabel("Normalized Intensity (0 to 1)")
    ax2.set_xlim(0, 1024)
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(RUN_DIAG_DIR / f"sub_vprof_{img_path.stem}.svg", format="svg")
    plt.close()

    full_profile = np.full(1024, np.nan)
    full_profile[start_y:CROP_BOTTOM] = norm_profile

    return {
        "filename": img_path.name,
        "streak_center_x": cx,
        "box_left": box_left,
        "box_right": box_right,
        "data_start_y": start_y,
        "void_baseline_val": round(void_baseline, 2),
        "curve_variance": curve_variance,
        "profile_array": full_profile,
    }


def main():
    if not INPUT_DIR.exists():
        print(f"Error: Could not find input directory at {INPUT_DIR}")
        return

    print(f"Starting Boxed Substrate Vertical Profiler v{VERSION}...")

    files = sorted(
        [
            f
            for f in INPUT_DIR.iterdir()
            if f.suffix.lower() in [".png", ".jpg"]
            and (f.name.endswith(".3.png") or f.name.endswith(".3.jpg"))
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
            RUN_OUTPUT_DIR / f"substrate_variance_report_{VERSION}.csv", index=False
        )

        df_profiles = pd.DataFrame(profile_matrix)
        df_profiles.index.name = "Pixel_Y"
        df_profiles.to_csv(
            RUN_OUTPUT_DIR / f"substrate_normalized_curves_{VERSION}.csv"
        )

        print(f"\nSuccess! Run {VERSION} completed.")
        print(
            f"Variance Report saved to: {RUN_OUTPUT_DIR / f'substrate_variance_report_{VERSION}.csv'}"
        )
        print(f"Plots saved to: {RUN_DIAG_DIR}")


if __name__ == "__main__":
    main()
