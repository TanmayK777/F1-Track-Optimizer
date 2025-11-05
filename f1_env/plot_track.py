import argparse
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import splprep, splev
from .track import Track

def smooth_path(xy, smoothness=300):
    """Return a smooth interpolated version of the path."""
    # Create spline representation of the curve
    tck, _ = splprep([xy[:,0], xy[:,1]], s=0.5)
    # Generate new smooth sample points
    u_new = np.linspace(0, 1, smoothness)
    x_new, y_new = splev(u_new, tck)
    return np.stack([x_new, y_new], axis=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="tracks/monza_track_fixed.json")
    args = ap.parse_args()
    
    tr = Track.from_json(args.track)
    xy = tr.centerline

    # --- Smooth the centerline ---
    smooth_xy = smooth_path(xy, smoothness=800)

    fig, ax = plt.subplots(figsize=(7,7))
    ax.plot(smooth_xy[:,0], smooth_xy[:,1], 'k-', lw=2, label='Smooth Centerline')

    # Track edges (also smoothed)
    half = tr.width_m / 2.0
    left = smooth_xy + half * np.column_stack((-np.gradient(smooth_xy[:,1]), np.gradient(smooth_xy[:,0])))
    right = smooth_xy - half * np.column_stack((-np.gradient(smooth_xy[:,1]), np.gradient(smooth_xy[:,0])))

    ax.plot(left[:,0], left[:,1], 'r--', lw=1)
    ax.plot(right[:,0], right[:,1], 'r--', lw=1)

    # Color by curvature
    sc = ax.scatter(smooth_xy[:,0], smooth_xy[:,1], c=tr.kappa[:len(smooth_xy)], s=8, cmap='plasma')
    plt.colorbar(sc, ax=ax, label='Curvature (1/m)')
    
    ax.set_aspect('equal', 'box')
    ax.set_title(f"{tr.name} | Smoothed length ≈ {tr.length:.1f} m")
    ax.legend()
    plt.grid(True, ls=':')
    plt.show()

if __name__ == "__main__":
    main()
