"""
threshold.py
------------
Threshold the continuous field phi into a binary solid/void mask.
"""

import numpy as np


def threshold_field(phi, level=0.0):
    """
    Binarize phi at the given level.

    Returns
    -------
    mask : bool ndarray, True where phi >= level (solid phase)
    """
    return phi >= level


def filling_fraction(phi, level=0.0):
    """Fraction of voxels in the solid phase."""
    mask = threshold_field(phi, level)
    return float(np.mean(mask))


def interface_area(phi, level=0.0, dx=1.0):
    """
    Estimate interface area as the number of voxel-face crossings
    (surface voxel count), normalized by dx^2.
    """
    mask = threshold_field(phi, level).astype(np.int8)
    # Count voxels adjacent to a phase boundary
    diff_x = np.abs(np.diff(mask, axis=0))
    diff_y = np.abs(np.diff(mask, axis=1))
    diff_z = np.abs(np.diff(mask, axis=2))
    area = (diff_x.sum() + diff_y.sum() + diff_z.sum()) * dx**2
    return float(area)
