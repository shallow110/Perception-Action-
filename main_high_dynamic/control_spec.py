

import math

import torch


REFERENCE_SCALE = torch.tensor(
    [30000.0, 10000.0, 3000.0, 1000.0, 1000.0, 1000.0],
    dtype=torch.float32,
)
CENTER_VALUES_DEG = (
    0.0, 55.0, 65.0, 75.0, 85.0, 90.0, 92.0,
    205.0, 215.0, 225.0, 235.0, 240.0,
)
HALF_VALUES_DEG = (
    0.0, 2.0, 3.0, 5.0, 7.0, 9.0, 11.0,
    13.0, 15.0, 18.0, 22.0, 28.0, 35.0,
)


def structured_window_codebook():

    values = []
    for center in CENTER_VALUES_DEG:
        radians = math.radians(center)
        for half in HALF_VALUES_DEG:
            values.append([math.sin(radians), math.cos(radians), half])
    return torch.tensor(values, dtype=torch.float32)
