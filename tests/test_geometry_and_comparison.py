import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord, FK5
from astropy.time import Time
import astropy.units as u

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from meteor_parallax import exact_parallax, los_from_az_alt, tangent_basis_az_alt


def test_exact_parallax_zero_and_transverse_baselines():
    los=los_from_az_alt(0.,0.)
    ea,el=tangent_basis_az_alt(0.,0.)
    direction,range2,x,y,sep=exact_parallax(np.zeros(3),los,100.,ea,el)
    np.testing.assert_array_equal(direction,los)
    assert (range2,x,y,sep)==(100.,0.,0.,0.)
    direction,range2,x,y,sep=exact_parallax(np.array([.1,0,0]),los,100.,ea,el)
    assert x==pytest.approx(-np.arctan(.001))
    assert y==0.
    assert sep==pytest.approx(np.arctan(.001),abs=1e-12)


def make_comparison(tmp_path):
    raw=SkyCoord(ra=np.array([10.05,10.15])*u.deg,dec=np.array([0.,0.])*u.deg,frame='icrs')
    date=raw.transform_to(FK5(equinox=Time('2020-12-11T15:20:03')))
    pd.DataFrame({'station':[0,0],'time[s]':[0.,.05],
        'ra[deg]':date.ra.deg,'dec[deg]':date.dec.deg}).to_csv(tmp_path/'master.tsv',sep='\t',index=False)
    pd.DataFrame({'ra_deg':[10.,10.2],'dec_deg':[0.,0.]}).to_csv(tmp_path/'circle.csv',index=False)
    corrected=pd.DataFrame({'station':[0,0],'time[s]':[0.,.05],
        'amos_ra_icrs_deg':raw.ra.deg,'amos_dec_icrs_deg':raw.dec.deg,
        'predicted_atlas_ra_deg':raw.ra.deg,'predicted_atlas_dec_deg':[100/3600,100/3600],
        'parallax_total_arcsec':[100.,100.],'amos_combined_sigma_arcsec':[1.,1.]})
    corrected.to_csv(tmp_path/'corrected.csv',index=False)
    return corrected


def run_comparison(tmp_path):
    args=[sys.executable,str(ROOT/'visualization/plot_amos_gcr_parallax_station.py'),
          str(tmp_path/'master.tsv'),str(tmp_path/'circle.csv'),str(tmp_path/'corrected.csv'),
          '--station','0','--output',str(tmp_path/'plot.png'),'--data-output',str(tmp_path/'result.csv')]
    env={**os.environ,'MPLCONFIGDIR':str(tmp_path/'mpl'),'MPLBACKEND':'Agg','PYTHONDONTWRITEBYTECODE':'1'}
    return subprocess.run(args,capture_output=True,text=True,env=env,timeout=60)


def test_comparison_uses_icrs_for_raw_and_corrected(tmp_path):
    make_comparison(tmp_path)
    result=run_comparison(tmp_path)
    assert result.returncode==0,result.stderr
    d=pd.read_csv(tmp_path/'result.csv')
    np.testing.assert_allclose(d.gcr_raw_cross_track_arcsec,0.,atol=1e-7)
    np.testing.assert_allclose(d.gcr_corrected_cross_track_arcsec,100.,atol=1e-7)
    np.testing.assert_allclose(d.amos_ra_deg,[10.05,10.15])
    assert np.max(np.abs(d.amos_tsv_ra_deg-d.amos_ra_deg))>.1


@pytest.mark.parametrize('problem',['duplicate','unmatched'])
def test_comparison_refuses_bad_timestamp_joins(tmp_path,problem):
    corrected=make_comparison(tmp_path)
    corrected['time[s]']=[0.,0.] if problem=='duplicate' else [0.,.1]
    corrected.to_csv(tmp_path/'corrected.csv',index=False)
    result=run_comparison(tmp_path)
    assert result.returncode!=0
    assert ('Duplicate' in result.stderr or 'duplicate' in result.stderr or 'Unmatched' in result.stderr)


def test_xml_overlay_does_not_need_tsv_ra_or_hour_angle(tmp_path):
    from astropy.io import fits
    from astropy.wcs import WCS
    header=WCS(naxis=2)
    header.wcs.crpix=[50.,50.]
    header.wcs.cdelt=[-.01,.01]
    header.wcs.crval=[184.5,-5.5]
    header.wcs.ctype=['RA---TAN','DEC--TAN']
    header.wcs.radesys='ICRS'
    fits.PrimaryHDU(np.arange(10000,dtype=float).reshape(100,100),header.to_header()).writeto(tmp_path/'image.fits')
    pd.DataFrame({'x_pix':[49.,50.],'y_pix':[49.,50.]}).to_csv(tmp_path/'centroids.csv',index=False)
    pd.DataFrame({'ra_deg':[184.4,184.6],'dec_deg':[-5.4,-5.6]}).to_csv(tmp_path/'circle.csv',index=False)
    (tmp_path/'amos.xml').write_text('<root lat="20.707403" lng="-156.256146" alt="3086" fps="20" y="2020" mo="12" d="11" h="15" m="20" s="2" tz="0"><ua2_fdata2 fno="20" az="308.332179817172" ev="50.3645628854722"/></root>')
    pd.DataFrame({'station':[0],'time[s]':[0.],'azi[deg]':[308.332179817172],
                  'alt[deg]':[50.3645628854722],'st.dist[km]':[129.314745]}).to_csv(tmp_path/'master.tsv',sep='\t',index=False)
    args=[sys.executable,str(ROOT/'visualization/overlay_atlas_with_amos_xml.py')]+[str(tmp_path/x) for x in ['image.fits','centroids.csv','circle.csv','amos.xml','master.tsv']]+['--station','0','--output',str(tmp_path/'overlay.png'),'--data-output',str(tmp_path/'positions.csv')]
    env={**os.environ,'MPLCONFIGDIR':str(tmp_path/'mpl'),'MPLBACKEND':'Agg','PYTHONDONTWRITEBYTECODE':'1'}
    result=subprocess.run(args,capture_output=True,text=True,env=env,timeout=60)
    assert result.returncode==0,result.stderr
    d=pd.read_csv(tmp_path/'positions.csv')
    assert d.time_utc.iloc[0]=='2020-12-11T15:20:03.000'
    assert d.raw_ra_deg.iloc[0]==pytest.approx(184.47272,abs=1e-4)
    assert d.coordinate_frame.iloc[0]=='ICRS'
    assert d.corrected_ra_deg.iloc[0]!=d.raw_ra_deg.iloc[0]


def test_mk_baseline_matches_ecef_distance():
    from astropy.coordinates import EarthLocation
    from meteor_parallax import fixed_baseline_enu_km
    mk=EarthLocation.from_geodetic(-155.477173*u.deg,19.823662*u.deg,4152*u.m)
    atlas=EarthLocation.from_geodetic(-156.257010*u.deg,20.707553*u.deg,3062.658*u.m)
    distance=np.linalg.norm([(x-y).to_value(u.km) for x,y in zip(atlas.geocentric,mk.geocentric)])
    assert np.linalg.norm(fixed_baseline_enu_km(19.823662,-155.477173,4152))==pytest.approx(distance,abs=1e-7)


def test_exact_xml_preparation_preserves_tsv_and_frame_time_origins(tmp_path):
    pd.DataFrame({'station':[1,1],'time[s]':[.033733,.133733],
        'ra[deg]':[100.,101.],'dec[deg]':[25.,26.]}).to_csv(tmp_path/'master.tsv',sep='\t',index=False)
    pd.DataFrame({'station':[1,1],'time_s':[.033733,.133733],
        'range_station1_km':[120.,119.],'baseline_horizontal_m':[127000.,127000.],
        'baseline_bearing_deg':[320.,320.],'baseline_delta_up_m':[-2300.,-2300.],
        'parallax_total_arcsec':[220000.,221000.]}).to_csv(tmp_path/'parallax.csv',index=False)
    pd.DataFrame({'station':[1,1],'time_s':[.033733,.133733],
        'coordinate_frame':['ICRS','ICRS'],'raw_ra_deg':[99.,100.],'raw_dec_deg':[25.,26.],
        'corrected_ra_deg':[152.,151.9],'corrected_dec_deg':[-16.,-16.1]}).to_csv(tmp_path/'exact.csv',index=False)
    result=subprocess.run([sys.executable,str(ROOT/'src/prepare_amos_atlas_parallax_station.py'),
        str(tmp_path/'master.tsv'),str(tmp_path/'parallax.csv'),'--station','1',
        '--obstime','2020-12-11T14:44:51','--xml-positions',str(tmp_path/'exact.csv'),
        '--output',str(tmp_path/'prepared.csv')],capture_output=True,text=True,timeout=30,
        env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
    assert result.returncode==0,result.stderr
    out=pd.read_csv(tmp_path/'prepared.csv')
    np.testing.assert_allclose(out['time[s]'],[.033733,.133733])
    np.testing.assert_allclose(out.time_s,[0.,.1],atol=1e-12)
    np.testing.assert_allclose(out.predicted_atlas_ra_deg,[152.,151.9])
    np.testing.assert_allclose(out.amos_ra_icrs_deg,[99.,100.])
