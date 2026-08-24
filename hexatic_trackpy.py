"""
Particle detection (trackpy) + hexatic order parameter (freud), matching the
normalization used by the Jupyter/track.py pipeline so results are comparable.
"""
import numpy as np
import pandas as pd
import trackpy as tp
import tifffile as tiff
import freud
import matplotlib.pyplot as plt

# ---- Config: edit these for your file ----
TIFF_PATH = "NaCl + 2um PS + Au Cit 100_ Light Intensity Trial 1 Redo_1_MMStack_Default.ome.tif"          # path to your TIFF stack
DIAMETER = 9
SEPARATION = 9
MINMASS = 100
PERCENTILE = 70
FRAME_WIDTH = 3200
FRAME_HEIGHT = 2200
# --------------------------------------------

def calc_hexatic_from_tracks(df, fw, fh, verbose=0):
    """Compute global mean |psi6| per frame using freud (bounded 0-1)."""
    frame_nums = []
    psi6_values = []

    hex_calc = freud.order.Hexatic(k=6)

    for frame_num, group in df.groupby("frame"):
        points_2d = group[["x", "y"]].to_numpy()
        n = len(points_2d)
        if n < 3:
            continue

        points_3d = np.zeros((n, 3), dtype=np.float32)
        points_3d[:, 0] = points_2d[:, 0] - fw / 2
        points_3d[:, 1] = points_2d[:, 1] - fh / 2

        box = freud.box.Box(Lx=fw, Ly=fh, is2D=True)

        hex_calc.compute(system=(box, points_3d), neighbors={"num_neighbors": 6})
        psi6_per_particle = hex_calc.particle_order

        mean_psi6 = np.mean(np.abs(psi6_per_particle))

        frame_nums.append(frame_num)
        psi6_values.append(mean_psi6)

        if verbose:
            print(f"Frame {frame_num}: N={n}, |psi6|={mean_psi6:.4f}")

    return frame_nums, psi6_values


def main():
    print(f"Loading {TIFF_PATH}...")
    v = tiff.imread(TIFF_PATH)
    print(f"Found {len(v)} frames.")

    tracking_rows = []
    counts = []

    for i in range(len(v)):
        f = tp.locate(
            v[i],
            diameter=DIAMETER,
            separation=SEPARATION,
            minmass=MINMASS,
            percentile=PERCENTILE,
        )

        counts.append(len(f))

        print(f"Frame {i}: {len(f)} particles detected")

        for _, row in f.iterrows():
            tracking_rows.append({
                "frame": i,
                "x": row["x"],
                "y": row["y"]
            })

    print("\nDetection statistics:")
    print(f"Minimum particles: {min(counts)}")
    print(f"Maximum particles: {max(counts)}")
    print(f"Average particles: {np.mean(counts):.2f}")
    print(f"Std deviation: {np.std(counts):.2f}")

    print("\nFrames with unusually few detections:")
    average = np.mean(counts)

    for i, count in enumerate(counts):
        if count < average * 0.9:
            print(f"Frame {i}: {count} particles")

    df = pd.DataFrame(tracking_rows)
    print(f"Total detections: {len(df)} across {df['frame'].nunique()} frames")

    print("Computing hexatic order parameter...")
    frame_nums, psi6 = calc_hexatic_from_tracks(df, FRAME_WIDTH, FRAME_HEIGHT, verbose=0)

    plt.figure(figsize=(10, 6))
    plt.plot(frame_nums, psi6, alpha=0.7)
    plt.xlabel("Frame")
    plt.ylabel(r"Global Hexatic Order $|\Psi_6|$")
    plt.title("Hexatic Order Parameter — Particle Tracking")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("hexatic_order.png", dpi=300)
    print("Saved hexatic_order.png")


if __name__ == "__main__":
    main()
