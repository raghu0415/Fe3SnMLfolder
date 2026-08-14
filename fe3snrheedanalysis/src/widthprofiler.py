import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, peak_widths, savgol_filter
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


BASE_DIAG = PROJECT_ROOT / "reports" / "figures" / "streak_widths"
VERSION = get_next_v(BASE_DIAG)

RUN_DIAG_DIR = BASE_DIAG / VERSION
RUN_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "streak_widths" / VERSION

for d in [RUN_DIAG_DIR, RUN_OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "mbe"

# --- CONFIGURATION ---
CROP_BOTTOM = 950
SEARCH_RADIUS = 90


def process_streak_width(img_path):
    img_raw = cv2.imread(str(img_path), 0)
    if img_raw is None:
        return None

    img = cv2.resize(img_raw, (1024, 1024))

    # 1. FIND THE CENTRAL STREAK AXIS
    h_profile = np.mean(img[450:574, :], axis=0)
    smoothed_h = savgol_filter(h_profile, 21, 3)

    peaks, _ = find_peaks(smoothed_h, prominence=10, distance=50)
    if len(peaks) == 0:
        return None

    center_area_peaks = [p for p in peaks if 350 < p < 674]
    if not center_area_peaks:
        center_area_peaks = peaks
    cx = max(center_area_peaks, key=lambda p: smoothed_h[p])

    # 2. FIND WHERE THE BLACK VOID STOPS
    center_line = np.mean(img[:, cx - 2 : cx + 3], axis=1)
    smoothed_center = savgol_filter(center_line, 11, 3)

    void_baseline = np.mean(smoothed_center[0:20])
    edge_pixels = np.where(smoothed_center > (void_baseline + 5))[0]

    start_y = edge_pixels[0] if len(edge_pixels) > 0 else 50
    start_y = min(max(start_y, 10), 400)

    # 3. CALCULATE WIDTH ROW-BY-ROW WITH LOCAL BASELINE CORRECTION
    raw_left_edges = []
    raw_right_edges = []

    for y in range(start_y, CROP_BOTTOM):
        row_slice = img[y, cx - SEARCH_RADIUS : cx + SEARCH_RADIUS].astype(float)
        smoothed_row = savgol_filter(row_slice, 15, 3)

        # --- THE FIX: Local Row Background Subtraction ---
        # We find the minimum values on the far left and far right of our search window
        local_bg_left = np.min(smoothed_row[:15])
        local_bg_right = np.min(smoothed_row[-15:])

        # Create a sloping baseline between the left and right valleys
        local_baseline = np.linspace(local_bg_left, local_bg_right, len(smoothed_row))

        # Subtract the local glow to mathematically "pop" the contrast naturally
        corrected_row = smoothed_row - local_baseline
        corrected_row = np.clip(corrected_row, 0, None)  # Prevent negative values
        # ------------------------------------------------

        row_peaks, _ = find_peaks(corrected_row, prominence=2)

        if len(row_peaks) > 0:
            closest_peak = row_peaks[np.argmin(np.abs(row_peaks - SEARCH_RADIUS))]

            # Now calculating widths on the perfectly flattened, background-free row
            widths, width_heights, left_ips, right_ips = peak_widths(
                corrected_row, [closest_peak], rel_height=0.5
            )

            abs_left = (cx - SEARCH_RADIUS) + left_ips[0]
            abs_right = (cx - SEARCH_RADIUS) + right_ips[0]

            raw_left_edges.append(abs_left)
            raw_right_edges.append(abs_right)
        else:
            raw_left_edges.append(np.nan)
            raw_right_edges.append(np.nan)

    # 4. CLEAN AND SMOOTH THE ENVELOPE
    left_series = pd.Series(raw_left_edges).interpolate().bfill().ffill().values
    right_series = pd.Series(raw_right_edges).interpolate().bfill().ffill().values

    smooth_left = savgol_filter(left_series, 71, 3)
    smooth_right = savgol_filter(right_series, 71, 3)

    final_widths = smooth_right - smooth_left
    y_pixels = np.arange(start_y, CROP_BOTTOM)

    # 5. DIAGNOSTIC PLOTTING
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1]}
    )

    # We still show you the raw, unaltered image on the left!
    ax1.imshow(img, cmap="gray")
    ax1.axhline(
        start_y, color="lime", linestyle="-", alpha=0.5, label=f"Start (Px {start_y})"
    )

    ax1.plot(smooth_left, y_pixels, color="cyan", lw=2, label="FWHM Left Edge")
    ax1.plot(smooth_right, y_pixels, color="magenta", lw=2, label="FWHM Right Edge")
    ax1.fill_betweenx(y_pixels, smooth_left, smooth_right, color="yellow", alpha=0.1)

    ax1.set_title(f"Baseline-Corrected Envelope: {img_path.name}")
    ax1.legend(loc="upper right")
    ax1.axis("off")

    ax2.plot(y_pixels, final_widths, color="purple", lw=2, label="Streak Width (FWHM)")
    ax2.set_title(f"Vertical Width Modulation")
    ax2.set_xlabel("Vertical Pixel Position (Top -> Bottom)")
    ax2.set_ylabel("FWHM Width (Pixels)")
    ax2.set_xlim(0, 1024)
    ax2.set_ylim(0, np.max(final_widths) * 1.3)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(RUN_DIAG_DIR / f"width_map_{img_path.stem}.svg", format="svg")
    plt.close()

    full_width_profile = np.full(1024, np.nan)
    full_width_profile[start_y:CROP_BOTTOM] = final_widths

    return {
        "filename": img_path.name,
        "streak_center_x": cx,
        "data_start_y": start_y,
        "mean_width": round(np.mean(final_widths), 2),
        "width_variance": round(np.var(final_widths), 2),
        "profile_array": full_width_profile,
    }


def main():
    if not INPUT_DIR.exists():
        print(f"Error: Could not find input directory at {INPUT_DIR}")
        return

    print(f"Starting Local Baseline Width Profiler v{VERSION}...")
    files = sorted(
        [
            f
            for f in INPUT_DIR.iterdir()
            if f.suffix.lower() in [".png", ".jpg"] and not f.name.endswith(".3.png")
        ]
    )

    results = []
    width_matrix = {}

    for f in files:
        res = process_streak_width(f)
        if res:
            results.append({k: v for k, v in res.items() if k != "profile_array"})
            width_matrix[f.name] = res["profile_array"]
            print(f"  [OK] Processed {f.name}")

    if results:
        pd.DataFrame(results).to_csv(
            RUN_OUTPUT_DIR / f"width_metadata_{VERSION}.csv", index=False
        )

        df_widths = pd.DataFrame(width_matrix)
        df_widths.index.name = "Pixel_Y"
        df_widths.to_csv(RUN_OUTPUT_DIR / f"width_curves_{VERSION}.csv")

        print(f"\nSuccess! Run {VERSION} completed.")
        print(
            f"Width Curves saved to: {RUN_OUTPUT_DIR / f'width_curves_{VERSION}.csv'}"
        )
        print(f"Plots saved to: {RUN_DIAG_DIR}")


if __name__ == "__main__":
    main()
