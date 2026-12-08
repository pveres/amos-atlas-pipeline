"""Inspect image signal beyond the fitted ATLAS great-circle endpoints.

Map an ICRS spherical arc through the distorted FITS WCS and parameterize it by
cumulative detector distance. Sample and stack transverse cuts on that path,
then compare central excess with nearby off-trail control bands. Positions and
extensions are pixels, intensity ADU, and sky coordinates ICRS degrees.

Contrast divided by local MAD is a diagnostic, not a calibrated detection
significance. Extended positions are neither accepted astrometry nor timed
meteor detections. Called by automatic_trail.py with --extend-pixels through
the main extraction CLI; outputs include signal/profile CSVs and diagnostic PNGs.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import skycoord_to_pixel
from astropy.coordinates import SkyCoord
import astropy.units as u


def _unit_vectors(ra,dec):
    """Convert arrays of RA/Dec in degrees to rows of Cartesian unit directions."""
    ra=np.deg2rad(np.asarray(ra));dec=np.deg2rad(np.asarray(dec))
    return np.column_stack((np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)))


def great_circle_pixel_path(wcs,great_circle,extension_pixels,step_pixels):
    """Return arc samples, fitted length and a distance-to-(x,y,sky) callable.

    great_circle contains ICRS ra_deg/dec_deg; wcs includes detector distortion.
    Distances, step and extension are detector pixels, measured along the curved
    image path from the first fitted endpoint. Returned x/y are zero-based.
    Calling beyond the internally tabulated arc raises ValueError.
    """
    vectors=_unit_vectors(great_circle.ra_deg,great_circle.dec_deg)
    first,last=vectors[0],vectors[-1]
    normal=np.cross(first,last)
    length=np.linalg.norm(normal)
    if not np.isfinite(length) or length<1e-10:
        raise ValueError('Great-circle endpoints must define a nondegenerate short arc')
    normal/=length
    tangent=np.cross(normal,first)
    angle=math.atan2(last@tangent,last@first)
    def evaluate(theta):
        """Map spherical arc angles in radians to zero-based pixels and ICRS SkyCoord."""
        theta=np.asarray(theta)
        vec=np.cos(theta)[...,None]*first+np.sin(theta)[...,None]*tangent
        sky=SkyCoord(np.rad2deg(np.arctan2(vec[...,1],vec[...,0]))*u.deg,
                     np.rad2deg(np.arctan2(vec[...,2],np.hypot(vec[...,0],vec[...,1])))*u.deg,frame='icrs')
        x,y=skycoord_to_pixel(sky,wcs,origin=0,mode='all')
        return np.asarray(x),np.asarray(y),sky
    epsilon=min(1e-5,angle/100.)
    x,y,_=evaluate(np.array([0.,epsilon,angle-epsilon,angle]))
    first_scale=np.hypot(x[1]-x[0],y[1]-y[0])/epsilon
    last_scale=np.hypot(x[3]-x[2],y[3]-y[2])/epsilon
    if not np.isfinite([first_scale,last_scale]).all() or min(first_scale,last_scale)<=0:
        raise ValueError('Cannot determine endpoint pixel scales')
    # Generous initial angular coverage; final requested extent is selected in
    # measured image-plane arc length, not an assumed constant plate scale.
    extra0=1.5*(extension_pixels+10)/first_scale
    extra1=1.5*(extension_pixels+10)/last_scale
    points=max(100,int((angle+extra0+extra1)*max(first_scale,last_scale)*2)+1)
    theta=np.unique(np.r_[np.linspace(-extra0,angle+extra1,points),0.,angle])
    x,y,_=evaluate(theta)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Requested extrapolation leaves the usable WCS projection')
    cumulative=np.r_[0.,np.cumsum(np.hypot(np.diff(x),np.diff(y)))]
    cumulative-=np.interp(0.,theta,cumulative)
    fit_length=float(np.interp(angle,theta,cumulative))
    if cumulative[0]>-extension_pixels or cumulative[-1]<fit_length+extension_pixels:
        raise ValueError('WCS extrapolation is too distorted for requested pixel extent')
    def at_distance(distance):
        """Interpolate cumulative pixel distance to the spherical arc and WCS position."""
        distance=np.asarray(distance)
        if np.any(distance<cumulative[0]) or np.any(distance>cumulative[-1]):
            raise ValueError('Distance outside computed great-circle arc')
        return evaluate(np.interp(distance,cumulative,theta))
    samples=np.unique(np.r_[np.arange(-extension_pixels,0.,step_pixels),
        np.arange(0.,fit_length,step_pixels),np.arange(fit_length,fit_length+extension_pixels,step_pixels),
        fit_length+extension_pixels])
    return samples,fit_length,at_distance


def measure_profiles(crop,xmin,ymin,offsets,stack_positions,stack_normals):
    """Return stacked transverse ADU profiles and central/control-band diagnostics.

    crop is a scaled ADU image with full-image origin (xmin,ymin). Positions
    have shape (samples, stack, 2), normals the same shape, offsets are pixels.
    Bilinear cuts are averaged with majority coverage required. Contrast/MAD
    ignores covariance and is not a formal detection S/N.
    """
    points=stack_positions[:,:,None,:]+offsets[None,None,:,None]*stack_normals[:,:,None,:]
    sampled=map_coordinates(crop,[points[...,1]-ymin,points[...,0]-xmin],
        order=1,mode='constant',cval=np.nan,prefilter=False)
    count=np.sum(np.isfinite(sampled),axis=1)
    total=np.nansum(sampled,axis=1)
    profiles=np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)
    # Require a majority of along-track samples at each transverse pixel.
    profiles[count<(stack_positions.shape[1]+1)//2]=np.nan
    core=np.abs(offsets)<=8
    sides=np.abs(offsets)>=35
    left=(offsets>=-55)&(offsets<=-39)
    right=(offsets>=39)&(offsets<=55)
    rows=[]
    for profile in profiles:
        bg=profile[sides];bg=bg[np.isfinite(bg)]
        center=profile[core];center=center[np.isfinite(center)]
        valid=len(bg)>=20 and len(center)>=math.ceil(np.count_nonzero(core)*.8)
        background=float(np.median(bg)) if len(bg) else np.nan
        scatter=float(1.4826*np.median(np.abs(bg-background))) if len(bg) else np.nan
        excess=float(np.mean(center)-background) if valid else np.nan
        def control(mask):
            """Return finite sideband mean minus the adopted local ADU background."""
            values=profile[mask];values=values[np.isfinite(values)]
            return float(np.mean(values)-background) if len(values)>=10 else np.nan
        rows.append(dict(profile_usable=bool(valid),core_coverage=len(center)/np.count_nonzero(core),
            background_median_adu=background,background_mad_adu=scatter,
            core_mean_adu=float(np.mean(center)) if valid else np.nan,
            excess_mean_adu=excess,left_control_excess_adu=control(left),right_control_excess_adu=control(right),
            contrast_over_background_mad=excess/scatter if valid and scatter>0 else np.nan))
    return profiles,pd.DataFrame(rows)


def diagnose_endpoints(fits_path,great_circle,base,*,extension_pixels=1000.,step_pixels=20.,stack_size=9):
    """Write extended-arc signal/profile CSVs and plots; return summary and table.

    fits_path supplies scaled image slices/WCS, great_circle ICRS directions,
    and base the output filename prefix. Distances are pixels; stack_size is
    an odd count of one-pixel-spaced longitudinal cuts. No fit is extended and
    no new astrometric/timing observation is accepted by this diagnostic.
    """
    if not np.isfinite(extension_pixels) or extension_pixels<=0 or not np.isfinite(step_pixels) or step_pixels<=0:
        raise ValueError('Extension and diagnostic step must be finite and positive')
    if stack_size<1 or stack_size%2!=1:
        raise ValueError('Extension stack must be a positive odd integer')
    from automatic_trail import scaled_section
    with fits.open(fits_path,memmap=True,do_not_scale_image_data=True) as hdul:
        hdu=next((h for h in hdul if len(h.shape or ())==2),None)
        if hdu is None:raise ValueError('No 2-D FITS image')
        height,width=hdu.shape;wcs=WCS(hdu.header).celestial
        distance,fit_length,evaluate=great_circle_pixel_path(wcs,great_circle,extension_pixels,step_pixels)
        x,y,sky=evaluate(distance)
        stack_offsets=np.arange(-(stack_size//2),stack_size//2+1,dtype=float)
        stack_distance=distance[:,None]+stack_offsets[None,:]
        sx,sy,_=evaluate(stack_distance)
        sx0,sy0,_=evaluate(stack_distance-.5)
        sx1,sy1,_=evaluate(stack_distance+.5)
        tx=sx1-sx0;ty=sy1-sy0;norm=np.hypot(tx,ty)
        normals=np.stack((-ty/norm,tx/norm),axis=-1)
        stack_positions=np.stack((sx,sy),axis=-1)
        offsets=np.arange(-60.,61.)
        points=stack_positions[:,:,None,:]+offsets[None,None,:,None]*normals[:,:,None,:]
        xmin=max(0,int(np.floor(points[...,0].min()-2)));xmax=min(width,int(np.ceil(points[...,0].max()+2)))
        ymin=max(0,int(np.floor(points[...,1].min()-2)));ymax=min(height,int(np.ceil(points[...,1].max()+2)))
        if xmin>=xmax or ymin>=ymax:raise ValueError('All diagnostic samples are outside image')
        crop=scaled_section(hdu,(slice(ymin,ymax),slice(xmin,xmax)))
    profiles,measurements=measure_profiles(crop,xmin,ymin,offsets,stack_positions,normals)
    measurements.insert(0,'along_from_fit_start_pix',distance)
    measurements['distance_from_fit_end_pix']=distance-fit_length
    measurements['region']=np.where(distance<0,'before_fit',np.where(distance>fit_length,'after_fit','within_fit'))
    measurements['is_extrapolated']=(distance<0)|(distance>fit_length)
    measurements['used_for_astrometry']=False
    measurements['x_pix']=x;measurements['y_pix']=y
    measurements['ra_icrs_deg']=sky.ra.deg;measurements['dec_icrs_deg']=sky.dec.deg
    measurements['along_stack_pixels']=stack_size
    measurements['center_in_image']=(x>=0)&(x<=width-1)&(y>=0)&(y<=height-1)
    summary_path=str(base)+'_endpoint_signal.csv';measurements.to_csv(summary_path,index=False)
    dense_path=str(base)+'_endpoint_profiles.csv'
    nrows,ncolumns=profiles.shape
    pd.DataFrame(dict(along_from_fit_start_pix=np.repeat(distance,ncolumns),
        cross_offset_pix=np.tile(offsets,nrows),mean_adu=profiles.ravel(),
        is_extrapolated=np.repeat(measurements.is_extrapolated.to_numpy(),ncolumns))).to_csv(dense_path,index=False)
    _plots(measurements,profiles,offsets,fit_length,extension_pixels,str(base))
    return dict(extension_pixels=float(extension_pixels),diagnostic_step_pixels=float(step_pixels),
        along_stack_pixels=int(stack_size),fit_arc_length_pixels=fit_length,
        sample_count=len(measurements),usable_profiles=int(measurements.profile_usable.sum()),
        usable_extrapolated_profiles=int((measurements.profile_usable & measurements.is_extrapolated).sum()),
        signal_csv=summary_path,profiles_csv=dense_path,
        diagnostic_plot=str(base)+'_endpoint_diagnostics.png',cross_sections_plot=str(base)+'_endpoint_cross_sections.png',
        note='Diagnostic extrapolation only; contrast/MAD is not calibrated detection significance'),measurements


def _plots(table,profiles,offsets,length,extension,base):
    """Save excess/control and transverse-profile diagnostics around the fit ends."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=table.along_from_fit_start_pix.to_numpy()
    background=table.background_median_adu.to_numpy()
    fig,axes=plt.subplots(3,1,figsize=(13,10),constrained_layout=True)
    axes[0].plot(x,table.excess_mean_adu,label='Central aperture excess',color='tab:blue')
    axes[0].plot(x,table.left_control_excess_adu,label='Left off-trail control',alpha=.6)
    axes[0].plot(x,table.right_control_excess_adu,label='Right off-trail control',alpha=.6)
    axes[0].set_yscale('symlog',linthresh=max(1.,float(np.nanmedian(table.background_mad_adu))*3))
    axes[0].set_ylabel('Mean excess above local sky [ADU; symlog]');axes[0].legend(fontsize=8)
    axes[1].plot(x,table.contrast_over_background_mad,color='tab:blue')
    axes[1].set_yscale('symlog',linthresh=3.)
    axes[1].set_ylabel('Contrast / background MAD; symlog\n(not formal significance)')
    subtracted=profiles-background[:,None]
    finite=subtracted[np.isfinite(subtracted)]
    limit=max(1.,float(np.percentile(np.abs(finite),95))) if len(finite) else 1.
    axes[2].pcolormesh(x,offsets,subtracted.T,shading='nearest',cmap='RdBu_r',vmin=-limit,vmax=limit)
    axes[2].set_ylabel('Cross-track offset [pixels]')
    for ax in axes:
        ax.axvspan(0,length,color='gray',alpha=.1)
        ax.axvline(0,color='k',ls='--',lw=.8);ax.axvline(length,color='k',ls='--',lw=.8)
        ax.set_xlim(x[0],x[-1]);ax.set_xlabel('Image-plane distance from fit start [pixels]')
    fig.suptitle('Great-circle extrapolation: signal and nearby background; gray = original fitted arc')
    fig.savefig(base+'_endpoint_diagnostics.png',dpi=150);plt.close(fig)
    fractions=[-.8,-.4,-.1,.1]
    targets=[extension*f for f in fractions]+[length-extension*f for f in fractions[::-1]]
    fig,axes=plt.subplots(2,4,figsize=(15,7),constrained_layout=True)
    for i,(ax,target) in enumerate(zip(axes.ravel(),targets)):
        j=int(np.argmin(np.abs(x-target)))
        ax.plot(offsets,subtracted[j],color='tab:blue')
        ax.axhline(0,color='k',lw=.8);ax.axvspan(-8,8,color='tab:blue',alpha=.1)
        ax.axvspan(-60,-35,color='gray',alpha=.12);ax.axvspan(35,60,color='gray',alpha=.12)
        delta=x[j] if i<4 else x[j]-length
        ax.set_title(f'{"Fit-start" if i<4 else "Fit-end"}: {delta:+.0f} px; {table.region.iloc[j]}',fontsize=9)
        ax.set_xlabel('Cross-track offset [pixels]');ax.set_ylabel('ADU minus local background')
        if not table.profile_usable.iloc[j]:
            ax.text(.5,.5,'Insufficient in-image coverage',ha='center',transform=ax.transAxes,fontsize=8)
    fig.suptitle('Endpoint cross-sections: blue aperture, gray sky bands; extrapolations are not astrometry')
    fig.savefig(base+'_endpoint_cross_sections.png',dpi=150);plt.close(fig)
