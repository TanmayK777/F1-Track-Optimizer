import numpy as np   # Import NumPy for working with arrays and mathematical operations

# LOGIC: Finds the total distance of the path by measuring the distance between each point and adding them up
def cumulative_arclength(points: np.ndarray):  
    """Return cumulative distance along the polyline."""
    diffs = np.diff(points, axis=0, prepend=points[:1])  
    # Calculate the difference between each consecutive point along the path.
    # 'prepend=points[:1]' adds the first point at the start so the output length matches the input.
    
    seg = np.hypot(diffs[:, 0], diffs[:, 1])  
    # Use the Pythagoras theorem (sqrt(dx² + dy²)) to find the distance of each small segment.
    
    s = np.cumsum(seg)  
    # Take the cumulative sum of all segment distances to get total distance covered up to each point.
    
    s[0] = 0.0  
    # Ensure that the very first point has distance 0 (the start of the path).
    
    return s  
    # Return an array showing how far along the path each point is.


# LOGIC: Adds small evenly spaced points along the path to make it smoother and more uniform
def resample_polyline(points: np.ndarray, step: float):
    """Resample a polyline at roughly equal spacing (step in meters)."""
    
    s = cumulative_arclength(points)  
    # Calculate cumulative distance along the path to know how far each point is from the start.
    
    total = s[-1]  
    # Total distance is simply the last value of the cumulative distances.
    
    new_s = np.arange(0, total, step)  
    # Create evenly spaced distances from 0 to total length, separated by 'step' meters.
    
    if new_s[-1] < total:  
        new_s = np.append(new_s, total)  
        # If the final step value doesn't exactly reach the total length, add the total at the end manually.
    
    x = np.interp(new_s, s, points[:, 0])  
    # Interpolate (estimate) the x-coordinate for each of the new equally spaced distances.
    
    y = np.interp(new_s, s, points[:, 1])  
    # Do the same interpolation for y-coordinates.
    
    return np.stack([x, y], axis=1)  
    # Combine x and y back into coordinate pairs and return the new smooth, evenly spaced path.


# LOGIC: Finds the direction (tangent) of the path at each point
def unit_tangent(points: np.ndarray):
    d = np.gradient(points, axis=0, edge_order=2)  
    # Find how x and y change between points (essentially the slope or first derivative).
    
    t = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    # Normalize each direction vector so that every tangent arrow has a length of 1.
    # np.linalg.norm(d, axis=2) finds the magnitude (length) of each direction vector.
    # '1e-9' prevents division by zero if any vector is extremely small.
    
    return t  
    # Return the list of normalized tangent (forward) direction vectors.


# LOGIC: Finds the direction perpendicular to the tangent (sideways or normal direction)
def unit_normal(tangents: np.ndarray):
    n = np.zeros_like(tangents)  
    # Create an empty array with the same shape as tangents to store normal vectors.
    
    n[:, 0] = -tangents[:, 1]  
    n[:, 1] = tangents[:, 0]  
    # Rotate each tangent vector 90 degrees to get its perpendicular direction (normal vector).
    
    return n  
    # Return the set of normal vectors (pointing left or right of the path).


# LOGIC: Calculates how sharply the path bends at each point (curvature)
def curvature(points: np.ndarray):
    d1 = np.gradient(points, axis=0, edge_order=2)  
    # First derivative: how position changes between points (slope).
    
    d2 = np.gradient(d1, axis=0, edge_order=2)  
    # Second derivative: how the slope itself changes (how quickly direction changes).
    
    x1, y1 = d1[:, 0], d1[:, 1]  
    x2, y2 = d2[:, 0], d2[:, 1]  
    # Separate the x and y components of both first and second derivatives.
    
    num = np.abs(x1 * y2 - y1 * x2)  
    # Numerator of the curvature formula: measures how much the path direction is twisting.
    
    den = (x1 * x1 + y1 * y1) ** 1.5 + 1e-9  
    # Denominator: scales the result correctly and avoids division by zero.
    
    return num / den  
    # Return curvature values. 
    # A straight line gives curvature = 0, sharper corners give higher curvature.
