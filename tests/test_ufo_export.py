from pathlib import Path
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]


def inputs(tmp_path,bad_time=False):
    xml=tmp_path/'source.xml'
    xml.write_text('<ufoanalyzer_record y="2020" mo="12" d="11" h="15" m="20" s="2" fps="20" tz="0" lid="amos-hk" clip_name="example_amos-hk"><ua2_objects><ua2_object sigma.azi="3"><ua2_objpath><ua2_fdata2 fno="20" ra="1" dec="2" az="3" ev="4" mag="5"/><ua2_fdata2 fno="21" ra="1" dec="2" az="3" ev="4" mag="5"/></ua2_objpath></ua2_object></ua2_objects></ufoanalyzer_record>')
    pd.DataFrame({'station':[0,0],'time[s]':[0.,.025 if bad_time else .05],
       'predicted_atlas_ra_deg':[359.95,.05],'predicted_atlas_dec_deg':[.01,-.01]}).to_csv(tmp_path/'corrected.csv',index=False)
    pd.DataFrame({'ra_deg':[359.9,0.,.1],'dec_deg':[0.,0.,0.]}).to_csv(tmp_path/'circle.csv',index=False)
    return xml


def run(tmp_path):
    return subprocess.run([sys.executable,str(ROOT/'src/export_amos_gcr_ufo_xml_compatible.py'),
       str(tmp_path/'corrected.csv'),'--source-xml',str(tmp_path/'source.xml'),
       '--gcr-csv',str(tmp_path/'circle.csv'),'--station','0','--time-origin','first-measurement',
       '--output',str(tmp_path/'output.xml'),'--csv-output',str(tmp_path/'positions.csv')],
       env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True,timeout=30)


def test_projection_and_source_times_preserved_across_ra_wrap(tmp_path):
    source=inputs(tmp_path);before=source.read_bytes()
    result=run(tmp_path)
    assert result.returncode==0,result.stderr
    root=ET.parse(tmp_path/'output.xml').getroot()
    rows=root.findall('.//ua2_fdata2')
    assert [r.get('fno') for r in rows]==['20','21']
    from astropy.coordinates import SkyCoord, FK5, AltAz, EarthLocation
    from astropy.time import Time
    import astropy.units as u
    from astropy.utils import iers
    iers.conf.auto_download=False
    times=Time(['2020-12-11T15:20:03.000','2020-12-11T15:20:03.050'])
    exported=SkyCoord(ra=[float(r.get('ra')) for r in rows]*u.deg,
        dec=[float(r.get('dec')) for r in rows]*u.deg,frame=FK5(equinox=times))
    original=SkyCoord(ra=[359.95,.05]*u.deg,dec=[0.,0.]*u.deg,frame='icrs')
    assert (exported.icrs.separation(original).arcsec<1e-7).all()
    assert (abs(exported.dec.deg)>.1).all()  # Precession must actually occur.
    horizontal=original.transform_to(AltAz(obstime=times,pressure=0*u.hPa,
        location=EarthLocation(lat=20.707553*u.deg,lon=-156.257010*u.deg,height=3062.658*u.m)))
    for row,altaz in zip(rows,horizontal):
        assert float(row.get('az'))==pytest.approx((altaz.az.deg+180)%360,abs=1e-8)
        assert float(row.get('ev'))==pytest.approx(altaz.alt.deg,abs=1e-8)
    assert rows[0].get('mag')=='0'
    assert root.get('alt')=='3062.658'
    assert root.find('.//ua2_object').get('sigma.azi')=='0'
    table=pd.read_csv(tmp_path/'positions.csv')
    assert table.time_utc.tolist()==['2020-12-11T15:20:03.000Z','2020-12-11T15:20:03.050Z']
    assert table.within_measured_atlas_arc.all()
    assert (table.coordinate_frame=='ICRS').all()
    assert (table.xml_coordinate_frame=='FK5').all()
    assert table.gcr_dec_deg.abs().max()<1e-10
    assert table.xml_ra_deg.tolist()==pytest.approx([float(r.get('ra')) for r in rows])
    assert source.read_bytes()==before


def test_unmatched_source_timestamp_rejected(tmp_path):
    inputs(tmp_path,bad_time=True)
    result=run(tmp_path)
    assert result.returncode!=0
    assert 'does not match' in result.stderr
    assert not (tmp_path/'output.xml').exists()
