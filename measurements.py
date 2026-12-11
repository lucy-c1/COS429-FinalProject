# This class contains functions for storing and managing distances between pairs of keypoints

import json
import numpy as np

OUTLIER = 0.10 # flag measurements where scale differs from median by more than 10%

class Measurements:
    def __init__(self):
        # list stores dicts of 
        # - keypoint numbers a and b (-1 for a point that is not a keypoint), 
        # - 3D positions a_xyz and b_xyz of the two points (None if not given), 
        # - real distance (meters), 
        # - vggt distance (units), 
        # - ratio (real / vggt)
        self.pairs = []

    # a_xyz, b_xyz: 3D positions of the two points. Only needed for points that are not
    # keypoints (a or b is -1), so that has_pair can tell those points apart
    def add(self, a, b, real, vggt, a_xyz=None, b_xyz=None):
        self.pairs.append(dict(a=a, b=b, real=real, vggt=vggt, ratio= real/vggt,
                               a_xyz=self._as_list(a_xyz), b_xyz=self._as_list(b_xyz)))

    # 3d position as a plain list of floats (so it can be saved to json), or None
    @staticmethod
    def _as_list(xyz):
        return None if xyz is None else [float(v) for v in xyz]

    # return True if two points are the same point:
    # - keypoints are the same if they have the same number
    # - points that are not keypoints (number -1) are the same if they are at the same position.
    #   Without a position there is no way to tell, so they count as different
    @staticmethod
    def _same_point(k1, xyz1, k2, xyz2):
        if k1 >= 0 or k2 >= 0:
            return k1 == k2
        return xyz1 is not None and xyz2 is not None and bool(np.allclose(xyz1, xyz2))

    # remove, return the measurement at index <index>
    def remove(self, index):
        return self.pairs.pop(index)
    
    # get list of the distance pairs established
    def get_pairs(self):
        return self.pairs

    # return True if there exists an established distance measurement between a and b (in either order)
    # a_xyz, b_xyz: 3D positions, needed to recognise points that are not keypoints (a or b is -1)
    def has_pair(self, a, b, a_xyz=None, b_xyz=None):
        same = self._same_point
        for p in self.pairs:
            if (same(a, a_xyz, p["a"], p["a_xyz"]) and same(b, b_xyz, p["b"], p["b_xyz"])) or \
               (same(a, a_xyz, p["b"], p["b_xyz"]) and same(b, b_xyz, p["a"], p["a_xyz"])):
                return True
        return False

    # get scale of the environment (scale = median(meters / unit))
    # return None if empty
    # ^ NOTE: should it return None or something else?
    def get_scale(self):
        # taking median so that it can be robust to a bad measurement
        if not self.pairs:
            return None

        return float(np.median([p["ratio"] for p in self.pairs]))
    
    # return list of INDEXES of outlier pairs (empty list if there are no pairs)
    def get_outliers(self):
        scale = self.get_scale()
        outliers = []
        if scale is None:
            return outliers
        for i, p in enumerate(self.pairs):
            if abs( (p["ratio"] / scale) - 1 ) > OUTLIER:
                outliers.append(i)
        return outliers

# ----------------------------------------------------------------------------------------------------

    # saves info to <json_path> (json file)
    def save(self, json_path):
        with open(json_path, "w") as f:
            json.dump(
                dict(
                    scale_m_per_unit=self.get_scale(),
                    measurements=self.pairs
                ), f, indent=2
            )

    # returns a Measurements object with the information from <json_path>
    # usage: m = Measurements.load(json_path) 
    @classmethod
    def load(cls, json_path):
        with open(json_path) as f:
            data = json.load(f)
        m = cls()
        m.pairs = data["measurements"]
        return m

# ----------------------------------------------------------------------------------------------------

def main():
    pass

if __name__ == "__main__":
    main()
