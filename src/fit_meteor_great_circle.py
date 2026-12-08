#!/usr/bin/env python3
"""Fit an unweighted spherical great circle to measured meteor centroids.

The least-eigenvalue eigenvector of the unit-vector scatter matrix defines the
plane through the origin minimizing squared Cartesian normal components. Project
each direction onto that plane, unwrap the along-arc angles, and export a dense
arc plus signed angular cross-track residuals. RA wraparound is handled in 3-D.

Input RA/Dec are degrees, default ICRS; --input-frame fk5-j2000 explicitly
transforms that alternative to ICRS. Residuals are arcseconds and along-track
angles degrees. The fit supplies a global locus, not a timing law, independent
dense measurements or a trajectory solution. Run with an astrometry CSV and
explicit --output/--residuals paths; see docs/SCRIPTS.md.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import argparse
import numpy as np
import pandas as pd


def vectors(ra, dec):
    """Convert RA/Dec arrays in degrees to an (N,3) array of unit directions."""
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    return np.column_stack((np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)))


def coords(v):
    """Convert (N,3) unit directions to RA in [0,360) and Dec in degrees."""
    return np.mod(np.rad2deg(np.arctan2(v[:, 1], v[:, 0])), 360), np.rad2deg(np.arcsin(np.clip(v[:, 2], -1, 1)))


def main():
    """Fit the origin-centred spherical plane and write ICRS arc/residual CSVs."""
    p = argparse.ArgumentParser()
    p.add_argument('astrometry_csv')
    p.add_argument('--output', default='02a60586o0785c_meteor_great_circle_radec.csv')
    p.add_argument('--residuals', default='02a60586o0785c_meteor_great_circle_residuals.csv')
    p.add_argument('--samples', type=int, default=9600)
    p.add_argument('--input-frame', choices=('icrs','fk5-j2000'), default='icrs',
                   help='Frame of input RA/Dec; fitted output is ICRS')
    a = p.parse_args()
    df = pd.read_csv(a.astrometry_csv)
    required={'ra_deg','dec_deg'}
    if not required.issubset(df): p.error('Astrometry CSV requires ra_deg and dec_deg')
    values=df[['ra_deg','dec_deg']].to_numpy(float)
    if len(values)<3 or not np.isfinite(values).all():
        p.error('Need at least three finite astrometry positions')
    if a.samples<2: p.error('--samples must be at least 2')
    if a.input_frame=='fk5-j2000':
        from astropy.coordinates import SkyCoord, FK5
        from astropy.time import Time
        import astropy.units as units
        sky=SkyCoord(ra=values[:,0]*units.deg, dec=values[:,1]*units.deg,
                     frame=FK5(equinox=Time('J2000'))).icrs
        df['input_ra_deg']=df.ra_deg
        df['input_dec_deg']=df.dec_deg
        df['ra_deg']=sky.ra.deg
        df['dec_deg']=sky.dec.deg
    u = vectors(df.ra_deg.to_numpy(), df.dec_deg.to_numpy())
    eigenvalues, eigenvectors = np.linalg.eigh(u.T @ u)
    n = eigenvectors[:, 0]
    # Signed angular cross-track separation, in arcsec
    cross = np.rad2deg(np.arcsin(np.clip(u @ n, -1, 1))) * 3600
    if np.median(cross) < 0:
        n = -n
        cross = -cross
    projected = u - (u @ n)[:, None] * n
    projected /= np.linalg.norm(projected, axis=1)[:, None]
    # Reference direction: projection of first measured point; track coordinate follows data order.
    e1 = projected[0]
    e2 = np.cross(n, e1)
    angle = np.unwrap(np.arctan2(projected @ e2, projected @ e1))
    # Data are ordered along meteor, so use full min/max along-track extent.
    ts = np.linspace(angle.min(), angle.max(), a.samples)
    fitted = np.cos(ts)[:, None]*e1 + np.sin(ts)[:, None]*e2
    ra, dec = coords(fitted)
    pd.DataFrame({'line_index': np.arange(a.samples), 'ra_deg': ra, 'dec_deg': dec,
                  'along_track_deg': np.rad2deg(ts)}).to_csv(a.output, index=False)
    projected_ra, projected_dec = coords(projected)
    out = df[['sample_index', 'ra_deg', 'dec_deg']].copy() if 'sample_index' in df else df[['ra_deg', 'dec_deg']].copy()
    out['gcr_ra_deg'] = projected_ra
    out['gcr_dec_deg'] = projected_dec
    out['along_track_deg'] = np.rad2deg(angle)
    out['cross_track_arcsec'] = cross
    out.to_csv(a.residuals, index=False)
    print(f'Input measured points: {len(u)}')
    print(f'Great-circle normal (ICRS Cartesian): {n}')
    print(f'Along-track extent: {np.rad2deg(angle.max()-angle.min()):.6f} deg')
    print(f'Cross-track RMS: {np.sqrt(np.mean(cross**2)):.4f} arcsec')
    print(f'Cross-track median: {np.median(cross):.4f} arcsec')
    print(f'Cross-track max absolute: {np.max(np.abs(cross)):.4f} arcsec')
    print(f'Output: {a.output}\nResiduals: {a.residuals}')

if __name__ == '__main__':
    main()
