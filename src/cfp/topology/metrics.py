"""
metrics.py
----------
Aggregate all topology metrics into a single summary dict.
"""

from .threshold import filling_fraction, interface_area
from .connected_components import count_components, euler_characteristic_proxy
from .structure_factor import (
    dominant_length_scale, isotropy_score, periodicity_score, disorder_score
)


def compute_metrics(phi, dx=1.0, level=0.0):
    """
    Compute all topology metrics for a given field snapshot.

    Returns
    -------
    dict with keys:
        filling_fraction, interface_area,
        components_solid, components_void,
        euler_proxy,
        length_scale, isotropy_score,
        periodicity_score, disorder_score
    """
    ff = filling_fraction(phi, level)
    ia = interface_area(phi, level, dx)
    cc = count_components(phi, level)
    ep = euler_characteristic_proxy(phi, level)
    ls = dominant_length_scale(phi, dx)
    iso = isotropy_score(phi, dx)
    per = periodicity_score(phi, dx)
    dis = disorder_score(phi, dx)

    return {
        "filling_fraction": ff,
        "interface_area": ia,
        "components_solid": cc["components_solid"],
        "components_void": cc["components_void"],
        "euler_proxy": ep,
        "length_scale": ls,
        "isotropy_score": iso,
        "periodicity_score": per,
        "disorder_score": dis,
    }
