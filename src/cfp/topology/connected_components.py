"""
connected_components.py
-----------------------
Count connected components in the solid and void phases
using periodic boundary conditions.
"""

import numpy as np
from scipy.ndimage import label


def _wrap_pad(mask, connectivity=1):
    """
    Pad a 3D boolean array with one layer of periodic wrapping on each face.
    Used to approximate periodic connected components.
    """
    padded = np.pad(mask, pad_width=1, mode='wrap')
    return padded


def count_components(phi, level=0.0):
    """
    Count connected components in solid (phi>=level) and void (phi<level) phases.

    Returns
    -------
    dict with keys:
        components_solid : int
        components_void  : int
    """
    solid = phi >= level
    void = ~solid

    struct = np.ones((3, 3, 3), dtype=int)  # 26-connectivity

    # Use padded arrays for approximate periodic BC
    solid_padded = _wrap_pad(solid)
    void_padded = _wrap_pad(void)

    _, n_solid = label(solid_padded, structure=struct)
    _, n_void = label(void_padded, structure=struct)

    return {
        "components_solid": int(n_solid),
        "components_void": int(n_void),
    }


def euler_characteristic_proxy(phi, level=0.0):
    """
    Compute a proxy for the Euler characteristic using the solid mask.
    Uses the formula: chi ≈ V - E + F - C (voxel topology).
    This is a simplified estimate based on vertex/edge counts.
    """
    mask = (phi >= level).astype(np.int8)
    # Simple proxy: sum of (1 - 2*neighbor_fraction) over solid voxels
    # Positive chi → sphere-like; negative chi → tunnel-rich (bicontinuous)
    nx, ny, nz = mask.shape
    # Count solid voxels
    V = int(mask.sum())
    # Count shared faces between solid voxels (edges in voxel topology)
    E = 0
    for axis in range(3):
        shifted = np.roll(mask, 1, axis=axis)
        E += int((mask * shifted).sum())
    chi_proxy = V - E
    return chi_proxy
