import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('station_selector',Path(__file__).resolve().parents[1]/'src/select_amos_station.py')
selector=importlib.util.module_from_spec(spec);spec.loader.exec_module(selector)


def test_xml_identity_and_ambiguity():
    root=ET.fromstring('<ufoanalyzer_record fps="20"><ua2_objects><ua2_object><ua2_objpath><ua2_fdata2 fno="20" az="359.99" ev="40"/><ua2_fdata2 fno="21" az="0.01" ev="41"/></ua2_objpath></ua2_object></ua2_objects></ufoanalyzer_record>')
    data=pd.DataFrame({'station':[0,0,1,1],'time[s]':[0,.05,.02,.07],
                       'azi[deg]':[100,101,359.99,.01],'alt[deg]':[20,21,40,41]})
    assert selector.select_xml(data,root)==1
    duplicate=data[data.station==1].copy();duplicate['station']=2
    with pytest.raises(ValueError,match='ambiguous'):selector.select_xml(pd.concat([data,duplicate]),root)


def test_finite_arc_selection_and_ambiguity():
    from astropy.coordinates import SkyCoord, FK5
    from astropy.time import Time
    import astropy.units as u
    date='2020-12-11T15:20:03'
    icrs=SkyCoord([359.95,.05,180,181]*u.deg,[0,0,0,0]*u.deg,frame='icrs')
    source=icrs.transform_to(FK5(equinox=Time(date)))
    data=pd.DataFrame({'station':[0,0,1,1],'ra[deg]':source.ra.deg,'dec[deg]':source.dec.deg})
    circle=pd.DataFrame({'ra_deg':[359.9,0,.1],'dec_deg':[0,0,0]})
    assert selector.select_sky(data,circle,date)==0  # Opposite side of same great circle rejected.
    duplicate=data[data.station==0].copy();duplicate['station']=2
    with pytest.raises(ValueError,match='Ambiguous'):selector.select_sky(pd.concat([data,duplicate]),circle,date)


def test_explicit_xml_tolerance_preserves_strict_default():
    root=ET.fromstring('<ufoanalyzer_record fps="20"><ua2_objects><ua2_object><ua2_objpath><ua2_fdata2 fno="22" az="10" ev="40"/><ua2_fdata2 fno="23" az="11" ev="41"/></ua2_objpath></ua2_object></ua2_objects></ufoanalyzer_record>')
    data=pd.DataFrame({'station':[0,0],'time[s]':[0.,.05],
        'azi[deg]':[10.,11.],'alt[deg]':[40.+25/3600,41.+25/3600]})
    with pytest.raises(ValueError,match='missing'):selector.select_xml(data,root)
    assert selector.select_xml(data,root,tolerance_arcsec=40)==0
