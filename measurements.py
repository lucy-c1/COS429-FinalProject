# This class contains functions for storing and managing distances between pairs of keypoints

import json
import numpy as np

OUTLIER = 0.10 # flag measurements where scale differs from median by more than 10%

class Measurements:
    def __init__(self):
        # list stores dicts of 
        # - keypoint numbers a and b, 
        # - real distance (meters), 
        # - vggt distance (units), 
        # - ratio (real / vggt)
        self.pairs = []

    def add(self, a, b, real, vggt):
        self.pairs.append(dict(a=a, b=b, real=real, vggt=vggt, ratio= real/vggt))

    # remove, return the measurement at index <index>
    def remove(self, index):
        return self.pairs.pop(index)
    
    # get list of the distance pairs established
    def get_pairs(self):
        return self.pairs

    # return True if there exists an established distance measurement between a and b
    def has_pair(self, a, b):
        for p in self.pairs:
            if (a == p["a"] and b == p["b"]) or (a == p["b"] and b == p["a"]):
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
    
    # return list of INDEXES of outlier pairs
    def get_outliers(self):
        scale = self.scale()
        outliers = []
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
                    scale_m_per_unit=self.scale(),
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