from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from endpoint_diagnostics import great_circle_pixel_path,diagnose_endpoints,_unit_vectors


def setup_wcs():
    w=WCS(naxis=2)
    w.wcs.crpix=[256.,256.];w.wcs.crval=[359.99,0.]
    w.wcs.cdelt=[-1/3600,1/3600];w.wcs.ctype=['RA---TAN','DEC--TAN'];w.wcs.radesys='ICRS'
    gc=pd.DataFrame({'ra_deg':[(359.99-80/3600)%360,(359.99+80/3600)%360],'dec_deg':[0.,0.]})
    return w,gc


def test_spherical_extension_preserves_plane_and_pixel_distance_across_ra_wrap():
    w,gc=setup_wcs()
    distances,length,evaluate=great_circle_pixel_path(w,gc,100.,10.)
    assert distances[0]==-100.
    assert distances[-1]==pytest.approx(length+100.)
    assert length==pytest.approx(160.,abs=1e-3)
    x,y,sky=evaluate(distances)
    np.testing.assert_allclose(y,255.,atol=1e-6)
    np.testing.assert_allclose(x,335.-distances,atol=1e-3)
    normal=np.cross(*_unit_vectors(gc.ra_deg,gc.dec_deg))
    normal/=np.linalg.norm(normal)
    vectors=_unit_vectors(sky.ra.deg,sky.dec.deg)
    np.testing.assert_allclose(vectors@normal,0.,atol=1e-12)


def test_diagnostics_show_faint_continuation_then_background_and_never_accept_astrometry(tmp_path,monkeypatch):
    monkeypatch.setenv('MPLBACKEND','Agg')
    w,gc=setup_wcs()
    rng=np.random.default_rng(581)
    y,x=np.mgrid[:512,:512]
    inside=(x>=175)&(x<=335)
    faint=((x>=150)&(x<175))|((x>335)&(x<=360))
    data=1000.+rng.normal(0,2.,x.shape)+(100.*inside+12.*faint)*np.exp(-.5*((y-255)/2.)**2)
    path=tmp_path/'image.fits'
    fits.PrimaryHDU(data.astype(np.float32),w.to_header()).writeto(path)
    original=gc.copy(deep=True)
    metadata,table=diagnose_endpoints(path,gc,tmp_path/'test',extension_pixels=120.,step_pixels=4.,stack_size=3)
    pd.testing.assert_frame_equal(gc,original)
    assert not table.used_for_astrometry.any()
    assert {'before_fit','after_fit','within_fit'}==set(table.region)
    weak=table[table.is_extrapolated & table.x_pix.between(150,360)]
    far=table[(table.x_pix<130)|(table.x_pix>380)]
    assert weak.excess_mean_adu.mean()>2.
    assert abs(far.excess_mean_adu.mean())<.5
    assert Path(metadata['diagnostic_plot']).exists()
    assert Path(metadata['profiles_csv']).exists()
    assert Path(metadata['cross_sections_plot']).exists()


@pytest.mark.parametrize('kwargs',[{'extension_pixels':-1.},{'extension_pixels':float('nan')},
    {'step_pixels':0.},{'stack_size':2}])
def test_invalid_diagnostic_parameters_rejected_before_reading_fits(tmp_path,kwargs):
    _,gc=setup_wcs()
    with pytest.raises(ValueError):diagnose_endpoints('nonexistent.fits',gc,tmp_path/'unused',**kwargs)
