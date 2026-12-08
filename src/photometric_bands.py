"""Apply the nominal MPC ATLAS c-to-V magnitude offset.

V_approx = c - 0.05 follows the MPC BandConversion table:
https://minorplanetcenter.net/iau/info/BandConversion.txt . Inputs and outputs
are magnitudes; NaNs are preserved. This broad-band offset is not a calibrated
meteor-specific colour correction and has no assigned conversion uncertainty.
Native c-band measurements must be retained separately. Imported by comparison
and plotting scripts; this module has no CLI.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import numpy as np
MPC_C_TO_V = -0.05
MPC_BAND_SOURCE = "https://minorplanetcenter.net/iau/info/BandConversion.txt"

def atlas_c_to_v_approx(magnitude_c):
    """Return nominal V_approx = c - 0.05, preserving NaNs.

    Inputs are native c-band magnitudes. The offset is a passband convention,
    not a measured meteor colour; retain c separately and do not assign an
    unmeasured conversion uncertainty from this function.
    """
    return np.asarray(magnitude_c,dtype=float) + MPC_C_TO_V
