#!/usr/bin/env python3
"""Overlay measured detector centroids and the ICRS great-circle fit on FITS.

Map the spherical fitted locus through the full distorted celestial WCS using
zero-based pixels, and show full-image/zoom panels. Plot stride affects only
centroid display; it neither refits the locus nor changes exported astrometry.
Image intensities use an asinh stretch in ADU. This display script reads a full
floating-point image, unlike the cropped automatic extractor.

Run with FITS, astrometry CSV, GCR CSV and --output; see the event guides in docs/.
The legacy CLI executes at import, so invoke it as a script rather than a library.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import skycoord_to_pixel
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.visualization import ImageNormalize, ZScaleInterval, AsinhStretch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('fits', help='Original ATLAS FITS image')
p.add_argument('astrometry_csv', help='Meteor centroid CSV (x_pix,y_pix)')
p.add_argument('great_circle_csv', help='Fitted great-circle CSV (ra_deg,dec_deg)')
p.add_argument('--output', default='atlas_meteor_overlay.png')
p.add_argument('--margin', type=int, default=180, help='Pixels around meteor for zoom')
p.add_argument('--stride', type=int, default=20, help='Plot every Nth centroid')
a=p.parse_args()

with fits.open(a.fits, memmap=False) as hdul:
    hdu = next((h for h in hdul if h.data is not None and h.data.ndim >= 2), None)
    if hdu is None:
        p.error('No image data found in FITS')
    data = np.asarray(hdu.data, dtype=float).squeeze()
    if data.ndim != 2:
        p.error('Expected 2D image')
    wcs = WCS(hdu.header).celestial
    ny,nx=data.shape

m=pd.read_csv(a.astrometry_csv)
g=pd.read_csv(a.great_circle_csv)
for col in ('x_pix','y_pix'):
    if col not in m: p.error(f'Missing {col} in centroid CSV; columns: {list(m.columns)}')
for col in ('ra_deg','dec_deg'):
    if col not in g: p.error(f'Missing {col} in great-circle CSV')
xy=m[['x_pix','y_pix']].to_numpy(float)
xy=xy[np.isfinite(xy).all(axis=1)]
if len(xy)==0: p.error('No finite centroid coordinates')
# Original extraction coordinates are zero-based pixels; WCS origin=0.
sky=SkyCoord(g['ra_deg'].to_numpy(float)*u.deg,g['dec_deg'].to_numpy(float)*u.deg,frame='icrs')
gx,gy=skycoord_to_pixel(sky,wcs,origin=0,mode='all')
gxy=np.column_stack((gx,gy));gxy=gxy[np.isfinite(gxy).all(axis=1)]

xmin=max(0,int(np.floor(np.min(xy[:,0])-a.margin)))
xmax=min(nx,int(np.ceil(np.max(xy[:,0])+a.margin)))
ymin=max(0,int(np.floor(np.min(xy[:,1])-a.margin)))
ymax=min(ny,int(np.ceil(np.max(xy[:,1])+a.margin)))
if xmax<=xmin or ymax<=ymin: p.error('Meteor centroids lie outside image')
cut=data[ymin:ymax,xmin:xmax]
finite=cut[np.isfinite(cut)]
if finite.size==0: p.error('No finite image pixels in zoom region')
norm=ImageNormalize(finite,interval=ZScaleInterval(),stretch=AsinhStretch())
fig,axes=plt.subplots(1,2,figsize=(16,7),constrained_layout=True)
for ax,region in zip(axes,(False,True)):
    if region:
        ax.imshow(cut,origin='lower',cmap='gray',norm=norm,extent=(xmin-0.5,xmax-0.5,ymin-0.5,ymax-0.5))
        ax.set_xlim(xmin,xmax);ax.set_ylim(ymin,ymax)
        ax.set_title('Meteor region (zoom)')
    else:
        # Downsample for quick display of very large FITS files
        step=max(1,int(np.ceil(max(nx,ny)/2500)))
        ax.imshow(data[::step,::step],origin='lower',cmap='gray',
                  norm=ImageNormalize(finite,interval=ZScaleInterval(),stretch=AsinhStretch()),
                  extent=(-0.5,nx-0.5,-0.5,ny-0.5))
        ax.set_xlim(0,nx);ax.set_ylim(0,ny)
        ax.set_title('Full ATLAS FITS image')
    ax.plot(gxy[:,0],gxy[:,1],color='cyan',lw=1.5,label='ATLAS fitted great circle')
    pts=xy[::max(1,a.stride)]
    ax.scatter(pts[:,0],pts[:,1],s=10,facecolors='none',edgecolors='red',linewidths=.8,label='Measured ATLAS centroids')
    ax.set_xlabel('FITS x pixel (zero-based)');ax.set_ylabel('FITS y pixel (zero-based)')
    ax.legend(loc='best',fontsize=8)
fig.suptitle('ATLAS meteor: extracted centroids vs. fitted great circle')
fig.savefig(a.output,dpi=180)
plt.close(fig)
print('Saved:',a.output)
print('Centroids:',len(xy),'great-circle points:',len(gxy))
print('Meteor bounding box:',(xmin,xmax,ymin,ymax))
