import json
import numpy as np
from pathlib import Path
# Import the helper functions you wrote earlier
from .geom_utils import (
    resample_polyline,
    unit_tangent,
    unit_normal,
    curvature,
    cumulative_arclength
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

class Track:
    """Represents a racing track with centerline, width, curvature, and helper functions."""
    
    def __init__(self, name, width_m, surface, centerline_xy, timing_line):
        # Basic information about the track
        self.name = name                     # e.g., "Oval" or "Monza"
        self.width_m = width_m               # total width of the track in meters
        self.surface = surface               # surface type, e.g. "dry" or "wet"
        self.centerline_raw = np.asarray(centerline_xy, dtype=float)  # convert list to NumPy array
        self.timing_line = np.asarray(timing_line, dtype=float)       # start/finish line position
        
        # Distance between resampled points (smaller = smoother)
        self.step = 1.0  # 1 meter per point
        
        # Process the centerline using your geometry tools
        self.centerline = resample_polyline(self.centerline_raw, self.step)
        self.s = cumulative_arclength(self.centerline)  # distance along the track at each point
        self.tangent = unit_tangent(self.centerline)    # direction at each point
        self.normal = unit_normal(self.tangent)         # sideways (perpendicular) direction
        self.kappa = curvature(self.centerline)         # curvature (turn sharpness)
        self.length = float(self.s[-1])                 # total length of track (last value in s)
    
    @classmethod
    def from_json(cls, path):
        """Load a track definition from a JSON file."""
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate

        if not candidate.exists():
            fallback = candidate.with_name("monza_track.json")
            if fallback.exists():
                candidate = fallback

        data = json.loads(candidate.read_text())  # read and parse JSON data
        return cls(
            name=data["name"],
            width_m=float(data["width_m"]),
            surface=data.get("surface", "dry"),
            centerline_xy=data["centerline"],
            timing_line=data.get("timing_line", [0.0, 0.0])
        )
