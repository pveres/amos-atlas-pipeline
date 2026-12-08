#!/usr/bin/env python3
"""Measure interval-averaged angular speeds from adjacent meteor directions.

Sort each station/view by time and divide spherical unit-vector separation by
the actual interval. RA/Dec inputs are degrees, time seconds, and outputs
include degrees/s and arcsec/s. Master TSV directions retain their supplied
coordinate convention; a common fixed rotation leaves separations unchanged.
XML-derived comparison products are ICRS, and corrected ATLAS predictions are
used before GCR projection.

These are apparent angular rates, not km/s, instantaneous speeds, orbit fits or
measured decelerations. Different station summaries can cover different spans.
Run on a time-tagged CSV after the XML-position reduction, with --output and
optional column names. The supplied directions must use one consistent frame.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def intervals(table,time,ra,dec,event,view,station):
    """Return time-sorted adjacent spherical separations and average angular rates.

    table column names time/ra/dec specify seconds and sky degrees. event, view
    and station label the output without changing coordinates. Nonfinite data
    or duplicate/non-increasing sorted times raise ValueError. Vector atan2
    handles RA wraparound; returned rates are deg/s and arcsec/s, not km/s.
    """
    a=table.sort_values(time).copy()
    t=pd.to_numeric(a[time]).to_numpy(float)
    r=np.deg2rad(pd.to_numeric(a[ra]).to_numpy(float));d=np.deg2rad(pd.to_numeric(a[dec]).to_numpy(float))
    if not np.isfinite(np.c_[t,r,d]).all() or np.any(np.diff(t)<=0):
        raise ValueError(f'{event}/{view}/{station}: invalid coordinates or non-increasing times')
    v=np.c_[np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)]
    angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(v[:-1],v[1:]),axis=1),np.sum(v[:-1]*v[1:],axis=1)))
    out=pd.DataFrame(dict(event=event,view=view,station=station,
        start_time_s=t[:-1],end_time_s=t[1:],mid_time_s=(t[:-1]+t[1:])/2,
        interval_s=np.diff(t),separation_deg=angle,angular_speed_deg_s=angle/np.diff(t)))
    out['angular_speed_arcsec_s']=out.angular_speed_deg_s*3600
    if 'frame' in a:
        out['start_frame']=a.frame.to_numpy()[:-1];out['end_frame']=a.frame.to_numpy()[1:]
    if 'time_utc' in a:
        out['start_utc']=a.time_utc.to_numpy()[:-1];out['end_utc']=a.time_utc.to_numpy()[1:]
    return out


def main():
    """Write interval angular rates for a supplied CSV, grouped by station."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_file', type=Path, help='Time-tagged positions in one coordinate frame')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--time-column', default='time_s', help='Relative seconds')
    parser.add_argument('--ra-column', default='corrected_ra_deg', help='Right ascension in degrees')
    parser.add_argument('--dec-column', default='corrected_dec_deg', help='Declination in degrees')
    parser.add_argument('--station-column', default='station')
    args = parser.parse_args()
    table = pd.read_csv(args.csv_file)
    groups = table.groupby(args.station_column) if args.station_column in table else [(0, table)]
    result = []
    for station, group in groups:
        if len(group) < 2:
            parser.error(f'Station {station} needs at least two timed positions')
        result.append(intervals(group, args.time_column, args.ra_column, args.dec_column,
                                args.csv_file.stem, 'input', station))
    if not result:
        parser.error('Input contains no positions')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(result, ignore_index=True).to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
