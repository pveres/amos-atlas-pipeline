#!/usr/bin/env python3
"""Prepare selected-station, ATLAS-view ICRS positions for GCR registration.

Join a master TSV and its parallax CSV by station and rounded relative seconds,
rejecting duplicate/unmatched timestamps. With --xml-positions, use the existing
exact XML-based ICRS predictions. Otherwise apply the local tangent-plane
parallax geometry to TSV directions and transform assumed FK5 mean equinox-of-
date coordinates to ICRS. The assumed AMOS frame is not a confirmed XML standard;
for large baselines use the exact XML-position branch.

Angles are degrees, parallax and supplied sigmas arcseconds, ranges km. Output
time[s] retains TSV seconds; time_s starts at the first selected measurement.
The combined sigma is quadrature of user-supplied assumptions, not an empirically
validated error or timing covariance. This legacy CLI executes at import; use it
as a script with --station/--obstime and the appropriate inputs. See event guides
and docs/STATION_SELECTION.md; station 0/1 is local to each event, not a site ID.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import argparse
import sys
import numpy as np
import pandas as pd
from astropy.coordinates import FK5, SkyCoord
from astropy.time import Time
import astropy.units as units
from meteor_parallax import baseline_to_enu_km, los_from_az_alt, unit

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('tsv')
p.add_argument('parallax_csv')
p.add_argument('--xml-positions', help='Exact XML overlay positions CSV; use for large baselines instead of local tangent approximation')
p.add_argument('--station', type=int, default=1)
p.add_argument('--output', default='amos_atlas_parallax_corrected.csv')
p.add_argument('--obstime', required=True, help='UTC meteor date/time, e.g. 2020-12-11T15:20:02')
p.add_argument('--az-offset', type=float, default=180.)
p.add_argument('--lat', type=float, default=20.707403, help='AMOS station latitude (degrees)')
p.add_argument('--sigma-amos-arcsec', type=float, default=108.)
p.add_argument('--sigma-centroid-arcsec', type=float, default=108.)
a = p.parse_args()

t = Time(a.obstime, scale='utc')
m = pd.read_csv(a.tsv, sep='\t')
m = m[pd.to_numeric(m['station'], errors='coerce') == a.station].copy()
q = pd.read_csv(a.parallax_csv)
if m.empty:
    p.error(f'No TSV observations for station {a.station}')
if 'station' not in q:
    p.error('Parallax CSV missing station column')
q = q[pd.to_numeric(q['station'], errors='coerce') == a.station].copy()
if q.empty:
    p.error(f'No parallax observations for station {a.station}')
required = ['time_s', 'range_station1_km', 'baseline_horizontal_m',
            'baseline_bearing_deg', 'baseline_delta_up_m', 'parallax_total_arcsec']
missing = [c for c in required if c not in q]
if missing:
    p.error('Missing parallax CSV columns: ' + ', '.join(missing))
m['_key'] = pd.to_numeric(m['time[s]'], errors='raise').round(6)
q['_key'] = pd.to_numeric(q['time_s'], errors='raise').round(6)
if m['_key'].duplicated().any() or q['_key'].duplicated().any():
    p.error('Duplicate selected-station timestamps')
d = m.merge(q, on='_key', how='left', validate='one_to_one',
            indicator=True, suffixes=('', '_par'))
if (d['_merge'] != 'both').any():
    p.error('Unmatched TSV/parallax timestamps')

if a.xml_positions:
    positions=pd.read_csv(a.xml_positions)
    positions=positions[pd.to_numeric(positions['station'])==a.station].copy()
    if positions.empty or not positions['coordinate_frame'].eq('ICRS').all():
        p.error('Exact XML positions must contain selected-station ICRS directions')
    positions['_key']=pd.to_numeric(positions['time_s']).round(6)
    if positions['_key'].duplicated().any():p.error('Duplicate XML position timestamps')
    d=d.drop(columns='_merge').merge(positions,on='_key',how='left',validate='one_to_one',indicator=True)
    if (d['_merge']!='both').any():p.error('Missing exact XML projection for TSV timestamp')
    columns=['raw_ra_deg','raw_dec_deg','corrected_ra_deg','corrected_dec_deg']
    if not np.isfinite(d[columns].to_numpy(float)).all():p.error('Invalid exact XML positions')
    out=pd.DataFrame({
        'station':a.station,'time[s]':d['time[s]'],
        'time_s':pd.to_numeric(d['time[s]'])-pd.to_numeric(d['time[s]']).min(),
        'predicted_atlas_ra_deg':d['corrected_ra_deg'],
        'predicted_atlas_dec_deg':d['corrected_dec_deg'],
        'amos_ra_icrs_deg':d['raw_ra_deg'],'amos_dec_icrs_deg':d['raw_dec_deg'],
        'amos_ra_deg':d['ra[deg]'],'amos_dec_deg':d['dec[deg]'],
        'parallax_total_arcsec':d['parallax_total_arcsec'],
        'amos_combined_sigma_arcsec':np.hypot(a.sigma_amos_arcsec,a.sigma_centroid_arcsec),
        'coordinate_frame':'ICRS','projection_method':'exact XML AltAz/ECEF',
    })
    out.to_csv(a.output,index=False)
    print('Saved exact XML-based ICRS positions:',a.output,'rows',len(out))
    print('time[s] preserves TSV time; time_s is relative to first matched XML measurement')
    sys.exit(0)

pole = np.array([0., np.cos(np.deg2rad(a.lat)), np.sin(np.deg2rad(a.lat))])
rows = []
for _, r in d.iterrows():
    az = float(r['azi[deg]']) + a.az_offset
    u = los_from_az_alt(az, float(r['alt[deg]']))
    b = baseline_to_enu_km(r.baseline_horizontal_m,
                           r.baseline_bearing_deg, r.baseline_delta_up_m)
    u2 = unit(float(r.range_station1_km)*u - b)
    north = unit(pole - np.dot(pole, u)*u)
    east = unit(np.cross(north, u))
    den = float(np.dot(u2, u))
    x = float(np.dot(u2, east)/den)
    y = float(np.dot(u2, north)/den)
    ra = np.deg2rad(float(r['ra[deg]']))
    dec = np.deg2rad(float(r['dec[deg]']))
    uc = np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])
    ee = np.array([-np.sin(ra), np.cos(ra), 0.])
    nn = np.array([-np.sin(dec)*np.cos(ra), -np.sin(dec)*np.sin(ra), np.cos(dec)])
    corrected = unit(uc + x*ee + y*nn)
    date_ra = np.rad2deg(np.arctan2(corrected[1], corrected[0])) % 360
    date_dec = np.rad2deg(np.arcsin(corrected[2]))
    fk5_date = SkyCoord(ra=date_ra*units.deg, dec=date_dec*units.deg,
                        frame=FK5(equinox=t))
    icrs = fk5_date.transform_to('icrs')
    amos_icrs = SkyCoord(ra=float(r['ra[deg]'])*units.deg,
                         dec=float(r['dec[deg]'])*units.deg,
                         frame=FK5(equinox=t)).transform_to('icrs')
    implied_dec = np.rad2deg(np.arcsin(np.dot(pole, u)))
    rows.append({
        'station': a.station, 'time[s]': r['time[s]'],
        'predicted_atlas_ra_deg': icrs.ra.deg,
        'predicted_atlas_dec_deg': icrs.dec.deg,
        'predicted_atlas_fk5_date_ra_deg': date_ra,
        'predicted_atlas_fk5_date_dec_deg': date_dec,
        'parallax_total_arcsec': r.parallax_total_arcsec,
        'amos_combined_sigma_arcsec': np.hypot(a.sigma_amos_arcsec,
                                               a.sigma_centroid_arcsec),
        'amos_ra_deg': float(r['ra[deg]']),
        'amos_dec_deg': float(r['dec[deg]']),
        'amos_ra_icrs_deg': amos_icrs.ra.deg,
        'amos_dec_icrs_deg': amos_icrs.dec.deg,
        'geometry_declination_minus_tsv_arcsec':
            (implied_dec - float(r['dec[deg]']))*3600,
    })
out = pd.DataFrame(rows)
out.to_csv(a.output, index=False)
print('Saved', a.output, 'rows', len(out))
print('AMOS input frame: assumed FK5 equinox', t.isot)
print('ATLAS predicted coordinates: ICRS')
print('Max |declination consistency residual| arcsec:',
      out.geometry_declination_minus_tsv_arcsec.abs().max())
print('WARNING: AMOS frame is only approximately FK5-of-date (~20 arcsec mismatch observed).')
print('WARNING: sigma is assumed; parallax distance uncertainty is not propagated.')
