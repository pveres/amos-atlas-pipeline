#!/usr/bin/env python3
"""Plot selected-station ICRS predictions and supplied uncertainty near the GCR.

Join master rows to the already prepared ICRS correction table by station/time.
Use spherical finite-arc proximity to select points, optionally on corrected
rather than raw directions. Display raw/corrected directions, parallax vectors
and assumed combined-sigma ellipses; retain pre-projection cross-track residuals.

Sky angles/selection limits are degrees, residuals and sigmas arcseconds, and
time seconds. A projected RA ellipse radius includes 1/cos(Dec). These ellipses
represent supplied angular assumptions; range, absolute timing and covariance
are excluded. This script does not calculate new parallax or force points onto
the GCR. Run with master TSV, GCR CSV, prepared correction CSV and --station;
see the event guides. The legacy CLI executes at import.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
p=argparse.ArgumentParser()
p.add_argument('master_tsv');p.add_argument('gcr_csv');p.add_argument('parallax_csv',help='Previously computed AMOS-to-ATLAS 3D parallax correction CSV')
p.add_argument('--station',type=int,default=1,help='TSV station ID (default 1)')
p.add_argument('--select-corrected',action='store_true',help='Select by parallax-corrected proximity for distant AMOS sites')
p.add_argument('--max-cross-track-deg',type=float,default=0.5)
p.add_argument('--max-along-deg',type=float,default=0.5)
p.add_argument('--output',default='amos_atlas_gcr_parallax.png')
p.add_argument('--data-output',default='amos_atlas_gcr_parallax.csv')
a=p.parse_args()
m=pd.read_csv(a.master_tsv,sep='\t'); m=m[pd.to_numeric(m['station'],errors='coerce')==a.station].copy()
g=pd.read_csv(a.gcr_csv); prev=pd.read_csv(a.parallax_csv)
if m.empty: p.error(f'No TSV rows for station {a.station}')
if 'station' not in prev.columns: p.error('Corrected parallax CSV missing station')
if not (pd.to_numeric(prev.station,errors='coerce')==a.station).any(): p.error(f'No corrected parallax rows for station {a.station}')
def uv(ra,dec):
    """Convert RA/Dec degrees to Cartesian unit vectors for finite-arc selection."""
    r=np.deg2rad(np.asarray(ra,dtype=float));d=np.deg2rad(np.asarray(dec,dtype=float))
    return np.column_stack((np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)))
line=uv(g.ra_deg,g.dec_deg); start=line[0];end=line[-1]
normal=np.cross(start,end);normal/=np.linalg.norm(normal)
tangent=np.cross(normal,start);tangent/=np.linalg.norm(tangent)
cols=['time[s]','predicted_atlas_ra_deg','predicted_atlas_dec_deg',
      'parallax_total_arcsec','amos_combined_sigma_arcsec',
      'amos_ra_icrs_deg','amos_dec_icrs_deg']
missing=[c for c in cols if c not in prev]
if missing: p.error('Corrected CSV missing columns: '+', '.join(missing))
prev=prev.loc[pd.to_numeric(prev.station,errors='coerce')==a.station,cols].copy()
for table in (m,prev):
    table['_time_key']=pd.to_numeric(table['time[s]'],errors='raise').round(6)
    if table['_time_key'].isna().any() or table['_time_key'].duplicated().any():
        p.error('Missing or duplicate selected-station timestamps')
d=m.merge(prev.drop(columns='time[s]'),on='_time_key',how='left',validate='one_to_one',indicator=True)
if (d['_merge']!='both').any(): p.error('Unmatched selected-station correction timestamps')
if not np.isfinite(d[cols[1:]].to_numpy(float)).all():
    p.error('Corrected CSV contains non-finite coordinates or diagnostics')
u=uv(d.amos_ra_icrs_deg,d.amos_dec_icrs_deg)
cross=np.rad2deg(np.arcsin(np.clip(u@normal,-1,1)))
along=np.rad2deg(np.arctan2(u@tangent,u@start))
length=np.rad2deg(np.arctan2(end@tangent,end@start))
selection_cross,selection_along=cross,along
if a.select_corrected:
    selection_u=uv(d.predicted_atlas_ra_deg,d.predicted_atlas_dec_deg)
    selection_cross=np.rad2deg(np.arcsin(np.clip(selection_u@normal,-1,1)))
    selection_along=np.rad2deg(np.arctan2(selection_u@tangent,selection_u@start))
mask=(np.abs(selection_cross)<=a.max_cross_track_deg)&(selection_along>=-a.max_along_deg)&(selection_along<=length+a.max_along_deg)
d=d.loc[mask].copy()
if d.empty: p.error('No selected-station ICRS positions near the great-circle arc')
d['gcr_raw_cross_track_arcsec']=cross[mask]*3600
# This column follows the uncorrected ICRS position, not the corrected point.
d['gcr_along_track_deg']=along[mask]
d['amos_tsv_ra_deg']=d['ra[deg]'];d['amos_tsv_dec_deg']=d['dec[deg]']
d['amos_ra_deg']=d.amos_ra_icrs_deg;d['amos_dec_deg']=d.amos_dec_icrs_deg
d=d.drop(columns=['_time_key','_merge'])
corrected=d.predicted_atlas_ra_deg.notna()
uc=uv(d.loc[corrected,'predicted_atlas_ra_deg'],d.loc[corrected,'predicted_atlas_dec_deg'])
d['gcr_corrected_cross_track_arcsec']=np.nan
d.loc[corrected,'gcr_corrected_cross_track_arcsec']=np.rad2deg(np.arcsin(np.clip(uc@normal,-1,1)))*3600
d.to_csv(a.data_output,index=False)
fig,ax=plt.subplots(figsize=(12,7.5))
ax.plot(g.ra_deg,g.dec_deg,'k-',lw=2.1,label='ATLAS fitted great circle')
ax.scatter(d.amos_ra_deg,d.amos_dec_deg,c='#bc3d2c',marker='x',s=78,lw=2,label='AMOS selected station (near GCR)',zorder=4)
cor=d.loc[corrected]
ax.scatter(cor.predicted_atlas_ra_deg,cor.predicted_atlas_dec_deg,c='#1261a0',s=44,edgecolors='white',label='AMOS corrected to ATLAS',zorder=6)
for _,r in cor.iterrows():
    raw=(r.amos_ra_deg,r.amos_dec_deg);dest=(r.predicted_atlas_ra_deg,r.predicted_atlas_dec_deg)
    ax.annotate('',xy=dest,xytext=raw,arrowprops=dict(arrowstyle='-|>',color='#12847d',lw=1.6,mutation_scale=12))
    sig=r.amos_combined_sigma_arcsec/3600
    ax.add_patch(Ellipse(dest,2*sig/np.cos(np.deg2rad(dest[1])),2*sig,fill=False,edgecolor='#1261a0',alpha=.55,lw=1.1))
    ax.annotate(f'{r["time[s]"]:.2f}s',raw,xytext=(0,-15),textcoords='offset points',ha='center',fontsize=8)
ax.plot([],[],color='#12847d',label='Predicted parallax vector')
ax.plot([],[],color='#1261a0',alpha=.5,label='Assumed combined 1σ (range error excluded)')
ax.set_xlabel('ICRS right ascension (degrees)');ax.set_ylabel('ICRS declination (degrees)')
ax.set_aspect(1/np.cos(np.deg2rad(np.median(g.dec_deg))),adjustable='datalim')
ax.invert_xaxis();ax.grid(alpha=.2);ax.legend(loc='best',fontsize=9)
ax.set_title(f'ATLAS great-circle fit and AMOS station-{a.station} detections (ICRS; with parallax)')
fig.tight_layout();fig.savefig(a.output,dpi=210)
print(f'AMOS station-{a.station} nearby: {len(d)}; parallax corrections available: {corrected.sum()}')
print(d[['time[s]','gcr_raw_cross_track_arcsec','gcr_corrected_cross_track_arcsec']].to_string(index=False))
print('Saved',a.output,a.data_output)
