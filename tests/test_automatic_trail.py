from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from automatic_trail import scaled_section,detect_trails,run_automatic


def test_scaled_uint16_section_matches_physical_fits_data(tmp_path):
    image=np.array([[0,100,32768],[65535,40000,12]],dtype=np.uint16)
    path=tmp_path/'scaled.fits'
    fits.PrimaryHDU(image).writeto(path)
    with fits.open(path,memmap=True,do_not_scale_image_data=True) as hdul:
        actual=scaled_section(hdul[0],(slice(None),slice(None,None,2)))
    np.testing.assert_array_equal(actual,image[:,::2])


def test_no_contrast_or_short_streak_is_not_a_long_meteor():
    with pytest.raises(ValueError,match='contrast'):
        detect_trails(np.ones((512,512),dtype=np.float32),minimum_length=200)
    rng=np.random.default_rng(83)
    data=rng.normal(100.,1.,(512,512)).astype(np.float32)
    data[200:290,255:258]+=100.
    data[100:105,100:105]+=10000.
    with pytest.raises(ValueError):
        detect_trails(data,minimum_length=200)


def test_automatic_full_resolution_fit_ignores_brighter_star(tmp_path,monkeypatch):
    monkeypatch.setenv('MPLBACKEND','Agg')
    rng=np.random.default_rng(83)
    y,x=np.mgrid[:640,:640]
    # Long oblique streak with known center; a much brighter isolated star
    # cannot dominate the Hough continuity / length ranking.
    normal=(x-320.-.35*(y-320.))/np.sqrt(1+.35**2)
    along=(y>=80)&(y<=560)
    image=rng.normal(1000.,2.,x.shape)+80.*np.exp(-.5*(normal/1.8)**2)*along
    image+=30000.*np.exp(-.5*((x-470.)**2+(y-160.)**2)/2.**2)
    image=np.round(image).astype(np.uint16)
    w=WCS(naxis=2)
    w.wcs.crpix=[320,320];w.wcs.crval=[359.95,10.]
    w.wcs.cdelt=[-.001,.001];w.wcs.ctype=['RA---TAN','DEC--TAN'];w.wcs.radesys='ICRS'
    path=tmp_path/'synthetic.fits'
    fits.PrimaryHDU(image,w.to_header()).writeto(path)
    report=run_automatic(path,output_dir=tmp_path/'auto',preview_size=320,
                         min_length_pixels=300.,sample_step=4.)
    assert report['measured_length_pix']>=400
    data=pd.read_csv(tmp_path/'auto/synthetic_meteor_astrometry.csv')
    error=(data.x_pix-320.-.35*(data.y_pix-320.))/np.sqrt(1+.35**2)
    assert np.median(np.abs(error))<.2
    assert len(data)>75
    assert data.coordinate_frame.unique().tolist()==['ICRS']
    assert (tmp_path/'auto/synthetic_atlas_overlay.png').exists()
    residual=pd.read_csv(tmp_path/'auto/synthetic_meteor_great_circle_residuals.csv')
    assert np.sqrt(np.mean(residual.cross_track_arcsec**2))<1.
