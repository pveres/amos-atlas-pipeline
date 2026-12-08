#!/usr/bin/env python3
"""Select the event-local TSV station corresponding to the supplied AMOS XML.

Preferred selection matches horizontal directions and relative frame times,
requiring a unique station within the angular tolerance. The fallback compares
TSV sky positions with the finite ATLAS ICRS arc, transforming assumed FK5 mean
equinox-of-date input directions and rejecting close/ambiguous alternatives.

Station 0/1 is an event-local label, not a fixed observatory identity. Horizontal
angles and fallback limits are degrees; the XML match tolerance is arcseconds.
Only the chosen ID goes to stdout, diagnostics to stderr for shell use. Run with
--source-xml (preferred) or --gcr-csv plus --obstime; see docs/STATION_SELECTION.md.
Sky proximity is a selection heuristic, not independent association validation.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import argparse
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd


def vectors(ra, dec):
    """Convert longitude/latitude arrays in degrees to unit vectors for separation tests."""
    ra,dec=np.deg2rad(ra),np.deg2rad(dec)
    return np.column_stack((np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)))


def select_xml(table, root, tolerance_arcsec=1.):
    """Return the unique event-local station matching source XML directions/times.

    table supplies station, time[s], azi[deg] and alt[deg]; root is parsed XML.
    Require equal sample counts, matching relative fno/fps timing, and maximum
    spherical horizontal separation <= tolerance_arcsec. Both sources must use
    the same azimuth convention. Missing/ambiguous matches raise ValueError.
    """
    frames=root.findall('./ua2_objects/ua2_object/ua2_objpath/ua2_fdata2')
    if not frames or len(root.findall('./ua2_objects/ua2_object'))!=1:
        raise ValueError('XML must contain exactly one meteor with frame directions')
    fps=float(root.get('fps'))
    if not np.isfinite(fps) or fps<=0:
        raise ValueError('Invalid XML fps')
    frames=sorted(frames,key=lambda f:int(f.get('fno')))
    reference=vectors([float(f.get('az')) for f in frames],[float(f.get('ev')) for f in frames])
    times=np.array([int(f.get('fno'))/fps for f in frames]);times-=times[0]
    matches=[]
    for station,group in table.groupby('station'):
        group=group.sort_values('time[s]')
        if len(group)!=len(frames):continue
        relative=group['time[s]'].to_numpy(float);relative-=relative[0]
        if not np.allclose(relative,times,atol=1e-5,rtol=0):continue
        observed=vectors(group['azi[deg]'].to_numpy(float),group['alt[deg]'].to_numpy(float))
        separation=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(observed,reference),axis=1),
                                       np.sum(observed*reference,axis=1)))*3600
        maximum=float(np.max(separation))
        print(f'Station {int(station)}: XML maximum separation {maximum:.6f} arcsec',file=sys.stderr)
        if np.isfinite(maximum) and maximum<=tolerance_arcsec:matches.append(int(station))
    if len(matches)!=1:
        raise ValueError('XML station match missing or ambiguous; no station selected')
    return matches[0]


def select_sky(table, circle, obstime, max_distance_deg=.5, min_gap_deg=.1):
    """Return the uniquely closest station to a finite ICRS ATLAS arc.

    Transform TSV RA/Dec from assumed FK5 equinox obstime to ICRS, then score
    median spherical distance to the arc (including endpoint distances).
    max_distance_deg limits the winner, min_gap_deg its separation from the
    runner-up. This fallback is a heuristic and raises on ambiguous selection.
    """
    from astropy.coordinates import SkyCoord, FK5
    from astropy.time import Time
    import astropy.units as u
    arc=vectors(circle['ra_deg'].to_numpy(float),circle['dec_deg'].to_numpy(float))
    if len(arc)<3 or not np.isfinite(arc).all():raise ValueError('Invalid ATLAS arc')
    start,end=arc[0],arc[-1]
    normal=np.cross(start,end);norm=np.linalg.norm(normal)
    if norm<1e-10:raise ValueError('Degenerate ATLAS arc')
    normal/=norm;tangent=np.cross(normal,start)
    length=np.arctan2(end@tangent,end@start)
    if length<=0 or length>=np.pi:raise ValueError('ATLAS arc must be shorter than 180 degrees')
    scores=[]
    for station,group in table.groupby('station'):
        coords=SkyCoord(ra=group['ra[deg]'].to_numpy(float)*u.deg,
            dec=group['dec[deg]'].to_numpy(float)*u.deg,frame=FK5(equinox=Time(obstime))).icrs
        points=vectors(coords.ra.deg,coords.dec.deg)
        along=np.arctan2(points@tangent,points@start)
        cross=np.arcsin(np.clip(np.abs(points@normal),0,1))
        endpoint=np.minimum(np.arctan2(np.linalg.norm(np.cross(points,start),axis=1),points@start),
                            np.arctan2(np.linalg.norm(np.cross(points,end),axis=1),points@end))
        distance=np.where((along>=0)&(along<=length),cross,endpoint)
        score=float(np.rad2deg(np.median(distance)))
        if not np.isfinite(score):raise ValueError('Non-finite station coordinates')
        print(f'Station {int(station)}: median distance to finite ATLAS arc {score:.6f} deg',file=sys.stderr)
        scores.append((score,int(station)))
    scores.sort()
    if not scores or scores[0][0]>max_distance_deg:
        raise ValueError('No station close enough to ATLAS arc; no station selected')
    if len(scores)>1 and scores[1][0]-scores[0][0]<min_gap_deg:
        raise ValueError('Ambiguous sky proximity; provide --source-xml or select manually')
    return scores[0][1]


def main():
    """Validate selection inputs and print only the unique station ID to stdout."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tsv')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--source-xml',help='Identify the station belonging to this AMOS XML (preferred)')
    mode.add_argument('--gcr-csv',help='Fallback: nearest station to the finite ICRS ATLAS arc')
    parser.add_argument('--xml-tolerance-arcsec',type=float,default=1.,help='Maximum XML/TSV direction difference (default 1 arcsec)')
    parser.add_argument('--obstime',help='UTC date/time required for sky proximity')
    parser.add_argument('--max-distance-deg',type=float,default=.5)
    parser.add_argument('--min-gap-deg',type=float,default=.1)
    args=parser.parse_args()
    try:
        table=pd.read_csv(args.tsv,sep='\t')
        if table.empty:raise ValueError('Empty TSV')
        station_values=pd.to_numeric(table['station'],errors='raise').to_numpy(float)
        if not np.isfinite(station_values).all() or not (station_values==np.floor(station_values)).all():
            raise ValueError('Station IDs must be finite integers')
        table['station']=station_values.astype(int)
        if not np.isfinite(args.xml_tolerance_arcsec) or args.xml_tolerance_arcsec<=0:parser.error('Invalid XML tolerance')
        if args.source_xml:station=select_xml(table,ET.parse(args.source_xml).getroot(),args.xml_tolerance_arcsec)
        else:
            if not args.obstime:parser.error('--obstime is required with --gcr-csv')
            if args.max_distance_deg<=0 or args.min_gap_deg<0:parser.error('Invalid selection limits')
            station=select_sky(table,pd.read_csv(args.gcr_csv),args.obstime,args.max_distance_deg,args.min_gap_deg)
    except (ValueError,KeyError,TypeError,ET.ParseError) as exc:parser.error(str(exc))
    print(station)


if __name__=='__main__':main()
