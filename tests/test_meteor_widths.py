import sys
from pathlib import Path
import numpy as np
import pytest
from astropy.io import fits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from measure_meteor_widths import pupil_quadrature, source_profile, fit_profile, extract_profile


@pytest.mark.parametrize('epsilon',[0.,.5,.8])
def test_defocus_kernel_normalization_and_variance(epsilon):
    x,w=pupil_quadrature(2.,epsilon)
    assert w.sum()==pytest.approx(1.)
    assert (w*x).sum()==pytest.approx(0.,abs=1e-14)
    assert (w*x*x).sum()==pytest.approx(2.**2*(1+epsilon**2)/4)


@pytest.mark.parametrize('shape,width',[('gaussian',5.),('top-hat',50.)])
def test_forward_fit_recovers_intrinsic_width(shape,width):
    x=np.arange(-100.,101.)
    y=200.+.02*x+1000*source_profile(x-7.,width,3./2.354820045,shape,radius=1.,obstruction=.3)
    result,model=fit_profile(x,y,3.,1.,.3,model=shape)
    assert result['status']=='conditional_width'
    assert result['intrinsic_width_pix']==pytest.approx(width,abs=.01)
    assert result['center_offset_pix']==pytest.approx(7.,abs=.01)
    assert np.sqrt(np.nanmean((model-y)**2))<.01


def test_saturation_never_produces_intrinsic_width():
    x=np.arange(-100.,101.)
    y=200.+np.minimum(600.,1000.*np.exp(-.5*(x/20.)**2))
    result,model=fit_profile(x,y,3.,1.,saturated=True)
    assert result['status']=='saturated_excluded'
    assert np.isnan(result['intrinsic_width_pix'])
    assert np.isfinite(result['observed_fwhm_pix'])
    assert model is None


def test_raw_saturation_not_hidden_by_stacking():
    image=np.ones((101,101))*100.
    image[50,50]=10000.
    hdu=fits.PrimaryHDU(image)
    profile,saturated,peak=extract_profile(hdu,np.array([50.,50.]),np.array([0.,1.]),np.arange(-30.,31.),5,5000.)
    assert profile.max()<5000.
    assert saturated and peak==10000.


def test_missing_wing_rejected():
    x=np.arange(-100.,101.);y=np.exp(-x*x/10.)
    y[:10]=np.nan
    result,model=fit_profile(x,y,3.,1.)
    assert result['status']=='incomplete_profile'
    assert model is None


def test_diffuse_wings_cannot_replace_narrow_core_with_broad_fit():
    x=np.arange(-180.,181.)
    y=300.+10000*np.exp(-.5*(x/2.)**2)+2500*np.exp(-.5*(x/20.)**2)
    result,model=fit_profile(x,y,2.6,.25,model='gaussian')
    assert result['status']!='conditional_width' or result['intrinsic_width_pix']<7.


def test_cli_uses_atlas_range_and_keeps_saturated_rows_blank(tmp_path):
    import os
    import subprocess
    import pandas as pd
    from astropy.wcs import WCS
    from astropy.wcs.utils import pixel_to_skycoord
    wcs=WCS(naxis=2)
    wcs.wcs.crpix=[100.,100.];wcs.wcs.cdelt=[-.001,.001]
    wcs.wcs.crval=[10.,0.];wcs.wcs.ctype=['RA---TAN','DEC--TAN'];wcs.wcs.radesys='ICRS'
    yy,xx=np.mgrid[:200,:200]
    sigma=np.hypot(3.,4.)/2.354820045
    data=200.+1000*np.exp(-.5*((yy-99)/sigma)**2)
    hdu=fits.PrimaryHDU(data,wcs.to_header());hdu.header['SATURATE']=5000.
    hdu.writeto(tmp_path/'image.fits')
    sky=pixel_to_skycoord(np.linspace(40,160,5),np.full(5,99.),wcs).icrs
    pd.DataFrame({'ra_deg':sky.ra.deg,'dec_deg':sky.dec.deg}).to_csv(tmp_path/'circle.csv',index=False)
    targets=pixel_to_skycoord([60.,140.],[99.,99.],wcs).icrs
    pd.DataFrame({'station':[0,0],'time[s]':[0.,.05],
        'gcr_ra_deg':targets.ra.deg,'gcr_dec_deg':targets.dec.deg,
        'fno_source':[20,21],'time_utc':['2020-12-11T15:20:03.000Z','2020-12-11T15:20:03.050Z']}).to_csv(tmp_path/'timed.csv',index=False)
    pd.DataFrame({'station':[0,0],'time_s':[0.,.05],
        'range_station1_km':[20.,20.],'range_station2_km':[100.,200.]}).to_csv(tmp_path/'ranges.csv',index=False)
    script=Path(__file__).resolve().parents[1]/'src/measure_meteor_widths.py'
    command=[sys.executable,str(script),str(tmp_path/'image.fits'),str(tmp_path/'circle.csv'),
        str(tmp_path/'timed.csv'),str(tmp_path/'ranges.csv'),'--stellar-fwhm','3.',
        '--halfwidth','30','--step','60','--model','gaussian','--output-dir',str(tmp_path/'out')]
    env={**os.environ,'MPLCONFIGDIR':'/private/tmp/amos-mpl','PYTHONDONTWRITEBYTECODE':'1'}
    result=subprocess.run(command,capture_output=True,text=True,timeout=30,env=env)
    assert result.returncode==0,result.stderr
    table=pd.read_csv(tmp_path/'out/image_width_at_amos.csv')
    np.testing.assert_allclose(table.range_atlas_km,[100.,200.])
    assert (table.status=='conditional_width').all()
    assert table.conditional_luminous_width_m.iloc[1]/table.conditional_luminous_width_m.iloc[0]==pytest.approx(2.,rel=.01)
    # A physical-width run must continue to emit audit rows while refusing saturated inference.
    result=subprocess.run(command+['--saturation','1000.'],capture_output=True,text=True,timeout=30,env=env)
    assert result.returncode==0,result.stderr
    table=pd.read_csv(tmp_path/'out/image_width_at_amos.csv')
    assert (table.status=='saturated_excluded').all()
    assert table.conditional_luminous_width_m.isna().all()


def test_saturated_plateau_width_retained_without_claiming_intrinsic():
    x=np.arange(-150.,151.)
    y=200.+1000*source_profile(x,80.,1.,'top-hat')
    result,model=fit_profile(x,y,2.354820045,.3,saturated=True,plateau_fraction=.8)
    assert result['status']=='saturated_excluded'
    assert 77.<result['observed_plateau_width_pix']<81.
    assert np.isnan(result['intrinsic_width_pix'])
    assert model is None


def test_plateau_threshold_is_explicit_and_changes_width():
    x=np.arange(-150.,151.)
    y=200.+1000*source_profile(x,80.,2.,'top-hat')
    low,_=fit_profile(x,y,4.70964,0.,saturated=True,plateau_fraction=.8)
    high,_=fit_profile(x,y,4.70964,0.,saturated=True,plateau_fraction=.9)
    assert high['observed_plateau_width_pix']<low['observed_plateau_width_pix']
