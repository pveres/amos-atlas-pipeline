#!/usr/bin/env python3
"""Export AMOS-timed ATLAS great-circle positions in a UFOAnalyzer XML container.

Use supplied ICRS GCR positions, or project parallax-corrected ATLAS-view AMOS
directions onto the fitted GCR plane. Preserve the original AMOS frame numbers,
FPS and UTC clip epoch. Projection enforces an on-GCR position; the sidecar's
projection displacement must be retained as an independent registration check.

Transform ICRS directions to the assumed AMOS FK5 mean equinox-of-date convention
at each timestamp, and compute ATLAS topocentric altitude/azimuth. Angles are
degrees; XML azimuth has a configurable offset (default south-zero). The source
frame convention remains an assumption. Copied calibration/photometry attributes
are compatibility placeholders, not new ATLAS measurements. Run with --source-xml
and the appropriate --gcr-csv; see the event guides in docs/.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import argparse
import csv
import math
import numpy as np
import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

LAT, LON, HEIGHT = 20.707553, -156.257010, 3062.658

def main():
    """Validate source frames, project/transform GCR positions and write XML plus audit CSV."""
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv_file',help='Corrected ICRS AMOS CSV, or an already projected GCR CSV')
    ap.add_argument('--source-xml',required=True,help='Original matching AMOS XML')
    ap.add_argument('--output',help='Explicit XML path; default: alongside input CSV, using source XML name with amos replaced by atlas')
    ap.add_argument('--csv-output',default='atlas_gcr_derived_timed.csv')
    ap.add_argument('--az-offset',type=float,default=180.,help='Offset to north-zero azimuth in degrees (default 180)')
    ap.add_argument('--station-id',default='atlas-hk')
    ap.add_argument('--gcr-csv',help='ATLAS fitted great-circle CSV; project predicted_atlas coordinates onto its plane')
    ap.add_argument('--station',type=int,help='Select event-local AMOS station from CSV')
    ap.add_argument('--time-origin',choices=('first-measurement','clip-start'),default='first-measurement',
                    help='Origin of CSV relative seconds; default first XML measurement')
    ap.add_argument('--atlas-lat',type=float,default=LAT)
    ap.add_argument('--atlas-lon',type=float,default=LON)
    ap.add_argument('--atlas-height-m',type=float,default=HEIGHT)
    args=ap.parse_args()
    if args.output is None:
        source_name=Path(args.source_xml).name
        output_name=source_name.replace('amos','atlas')
        if output_name==source_name:
            ap.error('Source XML filename contains no amos token; specify --output explicitly')
        args.output=str(Path(args.csv_file).parent/output_name)
    inputs={Path(args.source_xml).resolve(),Path(args.csv_file).resolve()}
    if args.gcr_csv:inputs.add(Path(args.gcr_csv).resolve())
    if (Path(args.output).resolve() in inputs or Path(args.csv_output).resolve() in inputs
            or Path(args.output).resolve()==Path(args.csv_output).resolve()):
        ap.error('XML and CSV outputs must differ from each other and inputs')
    tree=ET.parse(args.source_xml)
    root=tree.getroot()
    if root.tag!='ufoanalyzer_record': ap.error('Not a UFOAnalyzer XML record')
    if root.get('tz','0')!='0': ap.error('Nonzero tz: verify time convention')
    epoch=datetime(int(root.get('y')),int(root.get('mo')),int(root.get('d')),
        int(root.get('h')),int(root.get('m')),tzinfo=timezone.utc)+timedelta(seconds=float(root.get('s')))
    fps=float(root.get('fps'))
    if not math.isfinite(fps) or fps<=0: ap.error('Invalid fps')
    with open(args.csv_file,newline='') as f: rows=list(csv.DictReader(f))
    if not rows: ap.error('Empty CSV')
    if args.station is not None:
        rows=[r for r in rows if 'station' in r and int(float(r['station']))==args.station]
        if not rows:ap.error('No CSV rows for selected station')
    elif len({r.get('station','') for r in rows})>1:
        ap.error('Select --station for a multi-station CSV')
    if 'time_s' not in rows[0] and 'time[s]' in rows[0]:
        for r in rows:r['time_s']=r['time[s]']
    if args.gcr_csv:
        with open(args.gcr_csv,newline='') as stream:circle=list(csv.DictReader(stream))
        if len(circle)<3:ap.error('Great circle needs at least three samples')
        def vectors(ra,dec):
            """Convert RA/Dec arrays in degrees to Cartesian unit vectors for plane projection."""
            ra=np.deg2rad(ra);dec=np.deg2rad(dec)
            return np.column_stack((np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)))
        plane=vectors([float(r['ra_deg']) for r in circle],[float(r['dec_deg']) for r in circle])
        if not np.isfinite(plane).all():ap.error('Non-finite great-circle coordinates')
        values,axes=np.linalg.eigh(plane.T@plane)
        if values[1]<1e-10:ap.error('Degenerate great circle')
        normal=axes[:,0]
        if np.dot(np.cross(plane[0],plane[-1]),normal)<0:normal=-normal
        along_basis=np.cross(normal,plane[0])
        arc_end=np.arctan2(plane[-1]@along_basis,plane[-1]@plane[0])
        for r in rows:
            if not {'predicted_atlas_ra_deg','predicted_atlas_dec_deg'}.issubset(r):
                ap.error('Projection requires parallax-corrected predicted_atlas_ra_deg/dec_deg')
            vector=vectors([float(r['predicted_atlas_ra_deg'])],[float(r['predicted_atlas_dec_deg'])])[0]
            signed=float(vector@normal)
            point=vector-signed*normal;norm=float(np.linalg.norm(point))
            if not np.isfinite(norm) or norm<1e-10:ap.error('Direction cannot be projected onto great circle')
            point/=norm
            r['gcr_ra_deg']=str(np.degrees(np.arctan2(point[1],point[0]))%360)
            r['gcr_dec_deg']=str(np.degrees(np.arctan2(point[2],np.hypot(point[0],point[1]))))
            arc_position=float(np.arctan2(point@along_basis,point@plane[0]))
            r['gcr_along_track_deg']=str(np.degrees(arc_position))
            r['within_measured_atlas_arc']=str(-1e-8<=arc_position<=arc_end+1e-8)
            r['projection_separation_arcsec']=str(np.degrees(np.arcsin(np.clip(abs(signed),0,1)))*3600)
    for col in ('time_s','gcr_ra_deg','gcr_dec_deg'):
        if col not in rows[0]:ap.error('Missing '+col+'; use --gcr-csv to project corrected AMOS positions')
        if not all(math.isfinite(float(r[col])) for r in rows):ap.error('Non-finite '+col)
    rows.sort(key=lambda r:float(r['time_s']))
    if any(not -90<=float(r['gcr_dec_deg'])<=90 for r in rows):ap.error('Invalid declination')
    source_objects=root.findall('./ua2_objects/ua2_object')
    if len(source_objects)!=1:ap.error('Source XML must contain exactly one selected meteor object')
    source_frames=[int(n.get('fno')) for n in source_objects[0].findall('./ua2_objpath/ua2_fdata2')]
    if not source_frames or len(set(source_frames))!=len(source_frames):ap.error('Missing or duplicate source XML frames')
    origin=min(source_frames)/fps if args.time_origin=='first-measurement' else 0.
    fnums=[];times=[]
    for r in rows:
        seconds=float(r['time_s'])+origin
        frame=round(seconds*fps)
        if frame not in source_frames or abs(frame/fps-seconds)>1e-5:
            ap.error('CSV time does not match a source XML observation frame')
        fnums.append(frame);times.append(epoch+timedelta(seconds=frame/fps))
    if len(set(fnums))!=len(fnums):ap.error('Duplicate output frame numbers')
    try:
        from astropy.coordinates import SkyCoord, EarthLocation, AltAz, FK5
        from astropy.time import Time
        from astropy.utils import iers
        import astropy.units as u
        iers.conf.auto_download=False
        location=EarthLocation(lat=args.atlas_lat*u.deg,lon=args.atlas_lon*u.deg,height=args.atlas_height_m*u.m)
        coords=SkyCoord(ra=[float(r['gcr_ra_deg']) for r in rows]*u.deg,
                        dec=[float(r['gcr_dec_deg']) for r in rows]*u.deg,frame='icrs')
        observation_times=Time(times)
        # Reverse the assumed FK5-of-date -> ICRS ingestion conversion.
        # Equinox is the observation date, not a change to the frame timestamps.
        xml_coords=coords.transform_to(FK5(equinox=observation_times))
        altaz=coords.transform_to(AltAz(obstime=observation_times,location=location,pressure=0*u.hPa))
        az=[(float(v)+args.az_offset)%360 for v in altaz.az.deg]
        el=[float(v) for v in altaz.alt.deg]
        jd=lambda dt:Time(dt).jd
        method='Astropy'
    except ImportError:
        ap.error('Astropy is required; no approximate ICRS-to-AltAz fallback is used')

    # Reuse every source XML attribute so strict UFOAnalyzer parsers see the
    # same keys, including unconventional names such as sigma.azi.
    source_clip=root.get('clip_name','')
    root.set('clip_name',source_clip.replace(root.get('lid','amos-hk'),args.station_id))
    root.set('lid',args.station_id)
    root.set('observer',args.station_id)
    root.set('lng',f'{args.atlas_lon:.9f}')
    root.set('lat',f'{args.atlas_lat:.9f}')
    root.set('alt',f'{args.atlas_height_m:.3f}')
    root.set('memo','SYNTHETIC ATLAS: AMOS parallax-corrected and ATLAS GCR-constrained astrometry; RA/Dec assumed FK5 mean equinox-of-date')
    # Preserve clip epoch; generated samples retain the matched source frame numbers.
    objects=root.find('ua2_objects')
    if objects is None: ap.error('No ua2_objects in source XML')
    template=objects.find('ua2_object')
    if template is None: ap.error('No ua2_object in source XML')
    obj=copy.deepcopy(template)
    for child in list(objects): objects.remove(child)
    objects.append(obj)
    obj.set('fs',str(min(fnums)))
    obj.set('fe',str(max(fnums)))
    obj.set('fN',str(len(rows)))
    obj.set('sec',f'{(max(fnums)-min(fnums)+1)/fps:.8g}')
    obj.set('memo','SYNTHETIC: derived GCR RA/Dec; other template calibration fields not measured at ATLAS')
    # Do not retain the original AMOS fitted model coefficients as if they
    # belonged to ATLAS. Keep attributes for parser compatibility.
    for key in ('A0','X0','Y0','V','S','D','EPS','E','A','F0','P','Q',
                'CH1','CH2','CH3','CH4','magA','magB','magR2','magS',
                'sigma','sigma.azi','sigma.zen','cdeg','cdegmax'):
        if key in obj.attrib: obj.set(key,'0')
    for key in ('ddega','ddegm','errm'):
        if key in root.attrib: root.set(key,'0')
    path=obj.find('ua2_objpath')
    if path is None: ap.error('No ua2_objpath in source XML')
    sample=path.find('ua2_fdata2')
    if sample is None: ap.error('No ua2_fdata2 in source XML')
    for child in list(path): path.remove(child)
    outrows=[]
    for r,fno,dt,a,e,xml_coord in zip(rows,fnums,times,az,el,xml_coords):
        fd=ET.SubElement(path,'ua2_fdata2',dict(sample.attrib))
        fd.set('fno',str(fno))
        fd.set('az',f'{a:.10f}')
        fd.set('ev',f'{e:.10f}')
        fd.set('ra',f'{float(xml_coord.ra.deg):.12f}')
        fd.set('dec',f'{float(xml_coord.dec.deg):.12f}')
        for key in ('mag','b','bm','Lsum'):
            if key in fd.attrib: fd.set(key,'0')
        outrows.append({**r,'time_utc':dt.isoformat(timespec='milliseconds').replace('+00:00','Z'),
            'jd_utc':f'{jd(dt):.10f}','fno_synthetic':fno,'fno_source':fno,'csv_time_origin':args.time_origin,'coordinate_frame':'ICRS',
            'xml_coordinate_frame':'FK5',
            'xml_equinox':Time(dt).tt.isot,
            'xml_ra_deg':f'{xml_coord.ra.deg:.12f}','xml_dec_deg':f'{xml_coord.dec.deg:.12f}',
            'atlas_az_deg':f'{a:.10f}','atlas_alt_deg':f'{e:.10f}'})
    ET.indent(tree,space='  ')
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.csv_output).parent.mkdir(parents=True,exist_ok=True)
    tree.write(args.output,encoding='UTF-8',xml_declaration=True)
    with open(args.csv_output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(outrows[0]))
        writer.writeheader();writer.writerows(outrows)
    ET.parse(args.output)
    print('Wrote',args.output,'and',args.csv_output)
    print('UTC reference:',epoch.isoformat(),'fps:',fps,'az offset:',args.az_offset)
    print('XML RA/Dec: assumed AMOS FK5 mean equinox-of-date; audit GCR coordinates: ICRS')
    print('Synthetic frames:',fnums,'azimuth method:',method)

if __name__=='__main__':main()
