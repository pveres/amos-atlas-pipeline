#!/usr/bin/env python3
"""Predict ATLAS-view AMOS directions and overlay them with the measured trail.

Match original XML horizontal angles to the selected station's TSV rows for
slant range; verify relative frame timing. Reconstruct the finite-distance point
from XML AltAz and site coordinates in Earth-fixed space, subtract the ATLAS
site position, and transform each raw/corrected direction to ICRS at its UTC
frame time. Refraction is disabled (pressure zero); source azimuth is assumed
south-zero and clip time UTC. TSV RA/Dec are not used for this transformation.

Angles are degrees, ranges/ECEF vectors km, site height metres, and detector
positions zero-based pixels. Exported ICRS CSV positions are unprojected: their
distance from the ATLAS GCR remains visible, rather than being forced to zero.
This conditional transfer uses supplied ranges; it is not new triangulation.
Optional trajectory directions can be overlaid as a separate comparison.

Run with FITS, astrometry/GCR CSVs, original AMOS XML, TSV and verified --station;
see docs/SCRIPTS.md. Negative greyscale is the default; --image-polarity positive restores the
original bright-on-dark display. Negative rendering places the clipped-median
sky at white and stretches positive sky excess over --negative-range-sigma
robust sky sigmas; this is a display transform, not photometric subtraction.
This full-image plotting CLI executes at import.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import argparse
from datetime import datetime, timedelta, timezone
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import skycoord_to_pixel
from astropy.coordinates import SkyCoord, AltAz, EarthLocation
from astropy.time import Time
from astropy.utils import iers
import astropy.units as units
iers.conf.auto_download = False
from astropy.visualization import ImageNormalize, ZScaleInterval, AsinhStretch

P=argparse.ArgumentParser(description=__doc__)
P.add_argument('fits');P.add_argument('astrometry_csv');P.add_argument('great_circle_csv')
P.add_argument('hk_xml');P.add_argument('tsv')
P.add_argument('--xml-tolerance-arcsec',type=float,default=3.6,help='Maximum XML/TSV spherical direction difference (arcsec)')
P.add_argument('--station',type=int,required=True,help='Verified TSV station matching XML angles')
P.add_argument('--data-output',default='atlas_amos_xml_positions_ICRS.csv')
P.add_argument('--atlas-lat',type=float,default=20.707553)
P.add_argument('--atlas-lon',type=float,default=-156.257010)
P.add_argument('--atlas-height-m',type=float,default=3062.658)
P.add_argument('--triangulated-csv',default=None,help='Optional ICRS positions')
P.add_argument('--output',default='atlas_amos_xml_overlay.png')
P.add_argument('--margin',type=int,default=260);P.add_argument('--stride',type=int,default=20)
P.add_argument('--image-polarity',choices=('negative','positive'),default='negative',
    help='Negative = dark sources on white sky (default); positive = original display')
P.add_argument('--negative-range-sigma',type=float,default=30.,
    help='Negative display black level above sky in robust noise sigmas (default 30)')
P.add_argument('--zoom-only',action='store_true',help='Show only the meteor cutout')
P.add_argument('--radec-axes',action='store_true',help='Draw true ICRS RA/Dec WCS coordinates and grid without resampling the image')
P.add_argument('--angular-axes',action='store_true',help='Display local angular offsets in arcsec using the WCS scale at the retained trail midpoint')
P.add_argument('--event-label',default='',help='Optional paired catalogue designations for the plot title')
P.add_argument('--swap-axes',action='store_true',help='Transpose the display so a steep trail is horizontal; astrometry is unchanged')
a=P.parse_args()
if a.radec_axes and a.angular_axes:
    P.error('Choose either --radec-axes or --angular-axes')

def ecef(lat,lon,h):
    """Convert geodetic lat/lon degrees and height metres to WGS84 ECEF kilometres."""
    p,l=np.deg2rad([lat,lon]);f=1/298.257223563;es=f*(2-f);A=6378137.
    N=A/np.sqrt(1-es*np.sin(p)**2)
    return np.array([(N+h)*np.cos(p)*np.cos(l),(N+h)*np.cos(p)*np.sin(l),(N*(1-es)+h)*np.sin(p)])/1000

def enu_basis(lat,lon):
    """Return orthonormal East/North/Up ECEF axes at geodetic lat/lon in degrees."""
    p,l=np.deg2rad([lat,lon]);return (np.array([-np.sin(l),np.cos(l),0.]),
      np.array([-np.sin(p)*np.cos(l),-np.sin(p)*np.sin(l),np.cos(p)]),
      np.array([np.cos(p)*np.cos(l),np.cos(p)*np.sin(l),np.sin(p)]))


root=ET.parse(a.hk_xml).getroot()
lat,lon,h=[float(root.get(k)) for k in ('lat','lng','alt')]
S=ecef(lat,lon,h);A=ecef(a.atlas_lat,a.atlas_lon,a.atlas_height_m)
E,N,U=enu_basis(lat,lon)
tsv=pd.read_csv(a.tsv,sep='\t');tsv=tsv[pd.to_numeric(tsv.station)==a.station].copy()
if tsv.empty:P.error(f'No station={a.station} rows in TSV')
station_location=EarthLocation.from_geodetic(lon*units.deg,lat*units.deg,h*units.m)
atlas_location=EarthLocation.from_geodetic(a.atlas_lon*units.deg,a.atlas_lat*units.deg,a.atlas_height_m*units.m)
AE,AN,AU=enu_basis(a.atlas_lat,a.atlas_lon)
fps=float(root.get('fps'))
if not np.isfinite(fps) or fps<=0: P.error('Invalid XML frame rate')
if float(root.get('tz','0'))!=0: P.error('XML time-zone offset must be verified before processing non-UTC clips')
start=datetime(*(int(root.get(k)) for k in ['y','mo','d','h','m']),tzinfo=timezone.utc)+timedelta(seconds=float(root.get('s')))
used=set()
# Match original XML angles to the exact same observations in TSV.
obs=[]
for node in root.findall('.//ua2_fdata2'):
    fno=int(node.get('fno'));az=float(node.get('az'));alt=float(node.get('ev'))
    d_az=((tsv['azi[deg]'].to_numpy(float)-az+180)%360)-180
    d_alt=tsv['alt[deg]'].to_numpy(float)-alt
    # Spherical separation remains well behaved near the zenith and azimuth wrap.
    da=np.deg2rad(d_az);de=np.deg2rad(d_alt)
    hav=np.sin(de/2)**2+np.cos(np.deg2rad(alt))*np.cos(np.deg2rad(tsv['alt[deg]'].to_numpy(float)))*np.sin(da/2)**2
    separations=np.rad2deg(2*np.arcsin(np.sqrt(np.clip(hav,0,1))))*3600
    j=int(np.argmin(separations))
    if not np.isfinite(a.xml_tolerance_arcsec) or a.xml_tolerance_arcsec<=0:P.error('Invalid XML tolerance')
    if separations[j]>a.xml_tolerance_arcsec:
        P.error(f'XML frame {fno}: no matching TSV HK az/el; cannot obtain reliable range/LST')
    if j in used: P.error('Multiple XML frames matched the same TSV row')
    used.add(j)
    row=tsv.iloc[j];rng=float(row['st.dist[km]'])
    if not np.isfinite(rng) or rng<=0: P.error('Invalid meteor range')
    obstime=Time(start+timedelta(seconds=fno/fps))
    az_n=np.deg2rad((az+180)%360);el=np.deg2rad(alt)
    u=np.sin(az_n)*np.cos(el)*E+np.cos(az_n)*np.cos(el)*N+np.sin(el)*U
    raw_sky=SkyCoord(az=((az+180)%360)*units.deg,alt=alt*units.deg,
        frame=AltAz(obstime=obstime,location=station_location,pressure=0*units.hPa)).icrs
    v=rng*u-(A-S)
    atlas_az=np.rad2deg(np.arctan2(np.dot(v,AE),np.dot(v,AN)))%360
    atlas_alt=np.rad2deg(np.arctan2(np.dot(v,AU),np.hypot(np.dot(v,AE),np.dot(v,AN))))
    corrected_sky=SkyCoord(az=atlas_az*units.deg,alt=atlas_alt*units.deg,
        frame=AltAz(obstime=obstime,location=atlas_location,pressure=0*units.hPa)).icrs
    ra_raw,dec_raw=raw_sky.ra.deg,raw_sky.dec.deg
    ra_atlas,dec_atlas=corrected_sky.ra.deg,corrected_sky.dec.deg
    obs.append(dict(frame=fno,station=a.station,time_utc=obstime.utc.isot,time_s=float(row["time[s]"]),xml_az_deg=az,xml_alt_deg=alt,range_km=rng,
                    raw_ra_deg=ra_raw,raw_dec_deg=dec_raw,
                    corrected_ra_deg=ra_atlas,corrected_dec_deg=dec_atlas))
obs=pd.DataFrame(obs)
if obs.empty: P.error('No XML observations')
obs=obs.sort_values('frame')
relative_xml=(obs.frame.to_numpy()-obs.frame.iloc[0])/fps
relative_tsv=obs.time_s.to_numpy()-obs.time_s.iloc[0]
if not np.allclose(relative_xml,relative_tsv,atol=1e-5,rtol=0):
    P.error('XML frame cadence and matched TSV relative times disagree')
obs['coordinate_frame']='ICRS'
obs.to_csv(a.data_output,index=False)
print('XML measured directions and parallax projections:')
print(obs.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
with fits.open(a.fits,memmap=False) as hdul:
    hdu=next((h for h in hdul if h.data is not None and h.data.ndim>=2),None)
    if hdu is None:P.error('No image data in FITS')
    data=np.asarray(hdu.data,dtype=float).squeeze();wcs=WCS(hdu.header).celestial

ny,nx=data.shape
m=pd.read_csv(a.astrometry_csv);g=pd.read_csv(a.great_circle_csv)
xy=m[['x_pix','y_pix']].to_numpy(float);xy=xy[np.isfinite(xy).all(axis=1)]
def pixels(ra,dec):
    """Map ICRS RA/Dec degrees through the distorted WCS to zero-based (x,y) pixels."""
    sky=SkyCoord(np.asarray(ra,float)*units.deg,np.asarray(dec,float)*units.deg,frame='icrs')
    x,y=skycoord_to_pixel(sky,wcs,origin=0,mode='all')
    return np.column_stack((x,y))
gxy=pixels(g.ra_deg,g.dec_deg)
raw=pixels(obs.raw_ra_deg,obs.raw_dec_deg)
corrected=pixels(obs.corrected_ra_deg,obs.corrected_dec_deg)
tri=None
if a.triangulated_csv:
    t=pd.read_csv(a.triangulated_csv)
    cols=('predicted_atlas_ra_deg','predicted_atlas_dec_deg') if 'predicted_atlas_ra_deg' in t else ('ra_deg','dec_deg')
    tri=pixels(t[cols[0]],t[cols[1]])
if a.swap_axes:
    data=data.T; ny,nx=data.shape
    xy=xy[:,::-1]; gxy=gxy[:,::-1]; raw=raw[:,::-1]; corrected=corrected[:,::-1]
    if tri is not None: tri=tri[:,::-1]
allxy=np.vstack([xy,raw,corrected]+([tri] if tri is not None else []))
allxy=allxy[np.isfinite(allxy).all(axis=1)]
xmin=max(0,int(np.floor(allxy[:,0].min()-a.margin)))
xmax=min(nx,int(np.ceil(allxy[:,0].max()+a.margin)))
ymin=max(0,int(np.floor(allxy[:,1].min()-a.margin)))
ymax=min(ny,int(np.ceil(allxy[:,1].max()+a.margin)))
cut=data[ymin:ymax,xmin:xmax];finite=cut[np.isfinite(cut)]
negative=a.image_polarity=='negative'
if negative:
    if not np.isfinite(a.negative_range_sigma) or a.negative_range_sigma<=0:
        P.error('--negative-range-sigma must be finite and positive')
    # Estimate sky from a bounded sample of the zoom, rejecting stars/trail.
    # The same ADU limits serve both panels; the underlying image is untouched.
    sky_sample=finite[::max(1,len(finite)//200000)]
    for _ in range(3):
        sky=float(np.median(sky_sample))
        sky_sigma=float(1.4826*np.median(abs(sky_sample-sky)))
        if not np.isfinite(sky_sigma) or sky_sigma<=0:P.error('No usable sky scatter for negative display')
        sky_sample=sky_sample[abs(sky_sample-sky)<=3*sky_sigma]
    sky=float(np.median(sky_sample))
    sky_sigma=float(1.4826*np.median(abs(sky_sample-sky)))
    norm=ImageNormalize(vmin=sky,vmax=sky+a.negative_range_sigma*sky_sigma,stretch=AsinhStretch(a=.5),clip=True)
    print(f'Negative display only: white sky={sky:.3f} ADU; robust sky scatter={sky_sigma:.3f} ADU; black at sky+{a.negative_range_sigma:g} sigma')
else:
    norm=ImageNormalize(finite,interval=ZScaleInterval(),stretch=AsinhStretch())
cmap='gray_r' if negative else 'gray'
colours=(dict(gcr='#0072B2',centroid='#C43C39',raw='#007A3D',corrected='#8E2C88',parallax='#A85B00',tri='#404040',label='black')
    if negative else dict(gcr='cyan',centroid='red',raw='lime',corrected='yellow',parallax='orange',tri='magenta',label='yellow'))
subplot_kw={}
if a.radec_axes:
    from astropy.visualization.wcsaxes import WCSAxes
    from astropy.visualization.wcsaxes.wcsapi import WCSPixel2WorldTransform
    # invert_xy maps the transposed display back through the original full WCS,
    # preserving distortion terms rather than approximating angular tick labels.
    celestial_transform=WCSPixel2WorldTransform(wcs.low_level_wcs,invert_xy=a.swap_axes)
    subplot_kw=dict(axes_class=WCSAxes,transform=celestial_transform,
        coord_meta=dict(type=['longitude','latitude'],wrap=[360*units.deg,None],
                        unit=[units.deg,units.deg],name=['ra','dec'],
                        format_unit=[units.deg,units.deg]))
fig,axes=plt.subplots(1,1 if a.zoom_only else 2,figsize=(12,5) if a.zoom_only else (17,7),constrained_layout=True,subplot_kw=subplot_kw)
axes=np.atleast_1d(axes)
for ax,zoom in zip(axes,(True,) if a.zoom_only else (False,True)):
    if zoom:
        ax.imshow(cut,origin='lower',cmap=cmap,norm=norm,extent=(xmin-.5,xmax-.5,ymin-.5,ymax-.5))
        ax.set_xlim(xmin,xmax);ax.set_ylim(ymin,ymax);ax.set_title('Meteor region (zoom)')
    else:
        step=max(1,int(np.ceil(max(nx,ny)/2500)))
        ax.imshow(data[::step,::step],origin='lower',cmap=cmap,norm=norm,extent=(-.5,nx-.5,-.5,ny-.5))
        ax.set_xlim(0,nx);ax.set_ylim(0,ny);ax.set_title('Full ATLAS FITS')
    ax.plot(gxy[:,0],gxy[:,1],color=colours['gcr'],lw=1.5,label='ATLAS great circle')
    pts=xy[::max(1,a.stride)]
    ax.scatter(pts[:,0],pts[:,1],s=12,facecolors='none',edgecolors=colours['centroid'],linewidths=.8,label='ATLAS centroids')
    ax.plot(raw[:,0],raw[:,1],':',color=colours['raw'],lw=1.4)
    ax.scatter(raw[:,0],raw[:,1],s=70,marker='+',color=colours['raw'],linewidths=1.8,label='AMOS-Haleakala direction')
    ax.plot(corrected[:,0],corrected[:,1],'--',color=colours['corrected'],lw=1.2)
    ax.scatter(corrected[:,0],corrected[:,1],s=70,marker='x',color=colours['corrected'],linewidths=1.8,label='Predicted direction at ATLAS')
    for v,w in zip(raw,corrected):
        ax.plot([v[0],w[0]],[v[1],w[1]],color=colours['parallax'],lw=1,alpha=.8)
    if tri is not None:
        ax.plot(tri[:,0],tri[:,1],color=colours['tri'],lw=1,ls='--')
        ax.scatter(tri[:,0],tri[:,1],s=45,marker='s',facecolors='none',edgecolors=colours['tri'],label='AMOS HK/MK triangulated')
    if zoom:
        for f,(x,y) in zip(obs.frame,corrected):
            ax.annotate(str(f),(x,y),xytext=(-5 if x>nx-500 else 5,5),ha='right' if x>nx-500 else 'left',
                textcoords='offset points',color=colours['label'],fontsize=14,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=.8) if negative else None)
    ax.set_xlabel('FITS y pixel (zero-based)' if a.swap_axes else 'FITS x pixel (zero-based)');ax.set_ylabel('FITS x pixel (zero-based)' if a.swap_axes else 'FITS y pixel (zero-based)')
if a.radec_axes:
    for ax in axes:
        ra,dec=ax.coords[0],ax.coords[1]
        ra.set_format_unit(units.deg);dec.set_format_unit(units.deg)
        ra.set_major_formatter('d.dd');dec.set_major_formatter('d.dd')
        ra.set_ticks(number=5);dec.set_ticks(number=4)
        for coord in (ra,dec):
            coord.set_ticklabel(size=16,exclude_overlapping=True)
        ra.set_axislabel('ICRS right ascension (deg)',fontsize=18)
        dec.set_axislabel('ICRS declination (deg)',fontsize=18)
        # For the transposed steep trail, RA is near-vertical and Dec near-horizontal.
        ra.set_ticks_position('l' if a.swap_axes else 'b')
        ra.set_ticklabel_position('l' if a.swap_axes else 'b')
        ra.set_axislabel_position('l' if a.swap_axes else 'b')
        dec.set_ticks_position('b' if a.swap_axes else 'l')
        dec.set_ticklabel_position('b' if a.swap_axes else 'l')
        dec.set_axislabel_position('b' if a.swap_axes else 'l')
        ax.coords.grid(color='#666666',alpha=.25,linestyle=':',linewidth=.6)
if a.angular_axes:
    from matplotlib.ticker import FuncFormatter
    from astropy.wcs.utils import proj_plane_pixel_scales
    # Use angular distance between neighbouring WCS directions at the cutout
    # midpoint; tick conversion is explicitly local, without resampling the image.
    cx=(xmin+xmax)/2;cy=(ymin+ymax)/2
    ox,oy=(cy,cx) if a.swap_axes else (cx,cy)
    c0=wcs.pixel_to_world(ox,oy)
    sx=c0.separation(wcs.pixel_to_world(ox+1,oy)).arcsec
    sy=c0.separation(wcs.pixel_to_world(ox,oy+1)).arcsec
    if a.swap_axes: sx,sy=sy,sx
    for ax in axes:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos: f'{(value-cx)*sx:.0f}'))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos: f'{(value-cy)*sy:.0f}'))
        ax.set_xlabel('Local angular offset along detector '+('y' if a.swap_axes else 'x')+' (arcsec)')
        ax.set_ylabel('Local angular offset along detector '+('x' if a.swap_axes else 'y')+' (arcsec)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,fontsize=16,frameon=False)
if a.zoom_only:
    axes[0].set_title(a.event_label,fontsize=15)
    fig.set_size_inches(12,max(3.8,12*(ymax-ymin)/(xmax-xmin)+2.0))
else:
    fig.suptitle('ATLAS meteor trail and AMOS-Haleakala positions (ICRS)')
fig.savefig(a.output,dpi=180,bbox_inches='tight');plt.close(fig)
print('Saved:',a.output,a.data_output)
