import sys
from pathlib import Path
import numpy as np
import pytest
from astropy.io import fits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from meteor_photometry import subtract_background,magnitude,extract


def test_profile_flux_recovers_source_under_sloping_sky_and_sideband_star():
    x=np.arange(-240.,241.)
    source=500*np.exp(-.5*(x/4)**2)
    observed=350+.03*x+source
    observed[455]+=5000  # reject a contaminating sideband star, not the source
    corrected,bg=subtract_background(x,observed)
    aperture=abs(x)<=30
    assert corrected[aperture].sum()==pytest.approx(source[aperture].sum(),rel=1e-8)
    assert bg==pytest.approx(350)


def test_residence_time_recovers_known_constant_source_brightness():
    # A magnitude-2 source illuminates a pixel for 50 microseconds.
    zp=22.22;dwell=50e-6;counts=dwell*10**((zp-2)/2.5)
    assert magnitude(counts,dwell,zp)==pytest.approx(2)
    assert magnitude(counts,30,zp)>15
    assert np.isnan(magnitude(-1,dwell,zp))


def test_interpolation_saturation_is_aperture_specific():
    image=np.full((501,501),350.);image[250,270]=50000
    hdu=fits.PrimaryHDU(image)
    offsets=np.arange(-100.,101.)
    profile,sat=extract(hdu,np.array([250.2,250.]),np.array([1.,0.]),offsets,39024.)
    assert not sat[abs(offsets)<=10].any()
    assert sat[abs(offsets)<=30].any()
    assert profile.max()<50000






def test_adaptive_aperture_uses_observed_core_and_plateau():
    import pandas as pd
    from meteor_photometry import adaptive_halfwidth
    widths=pd.DataFrame({'along_pix':[0.,60.,120.],'observed_fwhm_pix':[6.,6.,6.],
        'observed_plateau_width_pix':[80.,80.,80.],'stellar_fwhm_pix':[3.,3.,3.]})
    assert adaptive_halfwidth(widths,60.,'0983')==16
    assert adaptive_halfwidth(widths,60.,'0930')==16
    assert adaptive_halfwidth(widths,60.,'0785')==52
