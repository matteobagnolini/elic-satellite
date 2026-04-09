import torch
import numpy as np
import PIL.Image as Image
from typing import Dict, List, Optional, Tuple, Union
from pytorch_msssim import ms_ssim


def compute_metrics(
    a: Union[torch.Tensor, np.ndarray, Image.Image],
    b: Union[torch.Tensor, np.ndarray, Image.Image],
    max_val: float = 255.0,
) -> Tuple[float, float]:
    """Returns PSNR and MS-SSIM between images `a` and `b`. """
    if isinstance(a, Image.Image):
        a = np.asarray(a)
    if isinstance(b, Image.Image):
        b = np.asarray(b)
    if isinstance(a, np.ndarray):
        a = torch.from_numpy(a.copy()).float().unsqueeze(0)
        if a.size(3) in [3, 4]:
            a = a.permute(0, 3, 1, 2)
    if isinstance(b, np.ndarray):
        b = torch.from_numpy(b.copy()).float().unsqueeze(0)
        if b.size(3) in [3, 4]:
            b = b.permute(0, 3, 1, 2)

    mse = torch.mean((a - b) ** 2).item()
    p = 20 * np.log10(max_val) - 10 * np.log10(mse)
    m = ms_ssim(a, b, data_range=max_val).item()
    return p, m
