import os
import numpy as np
import torch


class SatelliteToTensor:
    def __call__(self, img_array):
        if not isinstance(img_array, np.ndarray):
            raise TypeError(f"Expected numpy array, but got {type(img_array)}")
        return torch.from_numpy(img_array)
