import numpy as np

class TrackMath:
    @staticmethod
    def nearest_index(track, pos_xy):
        diff = track.centerline - pos_xy
        dist = np.hypot(diff[:, 0], diff[:, 1])
        return int(np.argmin(dist))

    @staticmethod
    def index_with_lookahead(track, i, lookahead_m):
        # convert a distance lookahead into an index step using the resample step
        step = max(track.step, 1e-6)
        k = int(round(lookahead_m / step))
        return (i + k) % track.centerline.shape[0]

    @staticmethod
    def lateral_offset_at(track, pos_xy, i):
        # signed lateral offset using local normal at index i
        diff = track.centerline[i] - pos_xy  # vector from car to track point
        return float(np.dot(diff, track.normal[i]))  # +ve = to the left

    @staticmethod
    def heading_error_rad(track, i, yaw_rad):
        # heading error between car yaw and track tangent (in radians, wrapped to [-pi, pi))
        tan = track.tangent[i]
        track_heading = np.arctan2(tan[1], tan[0])
        err = yaw_rad - track_heading
        # wrap to [-pi, pi)
        err = (err + np.pi) % (2*np.pi) - np.pi
        return err
