import argparse
import matplotlib.pyplot as plt
from .track import Track

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="tracks/oval.json")
    args = ap.parse_args()
    
    tr = Track.from_json(args.track)
    xy = tr.centerline

    fig, ax = plt.subplots(figsize=(7,7))
    ax.plot(xy[:,0], xy[:,1], 'k-', lw=2, label='Centerline')

    # Track edges
    half = tr.width_m / 2.0
    left = xy + half * tr.normal
    right = xy - half * tr.normal
    ax.plot(left[:,0], left[:,1], 'r--', lw=1)
    ax.plot(right[:,0], right[:,1], 'r--', lw=1)

    # Color by curvature
    sc = ax.scatter(xy[:,0], xy[:,1], c=tr.kappa, s=8, cmap='plasma')
    plt.colorbar(sc, ax=ax, label='Curvature (1/m)')
    
    ax.set_aspect('equal', 'box')
    ax.set_title(f"{tr.name} | length ≈ {tr.length:.1f} m")
    ax.legend()
    plt.grid(True, ls=':')
    plt.show()

if __name__ == "__main__":
    main()
