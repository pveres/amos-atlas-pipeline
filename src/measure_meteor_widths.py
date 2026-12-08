#!/usr/bin/env python3
"""Measure transverse optical widths along an ATLAS trail and at AMOS-timed points.

Extract bilinear cross-sections normal to the WCS-mapped ICRS great circle and
average a short longitudinal stack. Estimate the transverse stellar Gaussian PSF
from nearby image tiles. Fit a Gaussian or top-hat source convolved with that
PSF and a geometric finite-distance pupil kernel (Bektešević et al. 2018,
equation 6; https://doi.org/10.1093/mnras/stx3085). Saturated native support vetoes
intrinsic fits. Observed plateau widths are retained separately as diagnostics.

Detector lengths are pixels, local scales arcsec/pixel, adopted slant ranges km,
and conditional luminous widths metres: W = 2 R tan(theta/2). Gaussian source
FWHM, top-hat full width and observed high-level plateau width are distinct.
Infinity focus, pupil illumination/obstruction and Gaussian stellar PSFs are
assumptions; formal fit errors omit their uncertainty and range systematics.
The width describes time-integrated emission, not solid-body diameter. Supply
FITS, GCR, timed-position and parallax CSVs; see docs/TRAIL_WIDTHS.md and --help for CLI settings and quality flags.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.special import erf
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import skycoord_to_pixel, pixel_to_skycoord
from astropy.coordinates import SkyCoord
import astropy.units as u
from automatic_trail import scaled_section
from endpoint_diagnostics import great_circle_pixel_path
from meteor_trail_astrometry_adaptive import estimate_stellar_fwhm

FWHM=2.354820045
ARCSEC=206264.80624709636
PAPER='https://doi.org/10.1093/mnras/stx3085'


def pupil_quadrature(radius_pix, obstruction=0., n=24):
    """Normalized 1D projection of an annular pupil (paper equation 6).

    Gauss-Chebyshev quadrature of the second kind integrates the projected
    uniform disk. Subtract the obscured disk by area; this resolves subpixel
    defocus without rounding its kernel onto image pixels.
    """
    if not np.isfinite(radius_pix) or radius_pix<0 or not 0<=obstruction<1:
        raise ValueError('Invalid pupil geometry')
    if radius_pix==0:return np.array([0.]),np.array([1.])
    angle=np.arange(1,n+1)*np.pi/(n+1)
    x=radius_pix*np.cos(angle);weights=2*np.sin(angle)**2/(n+1)
    if obstruction:
        x=np.r_[x,x*obstruction]
        weights=np.r_[weights,-weights*obstruction**2]/(1-obstruction**2)
    return x,weights


def source_profile(x, width, sigma, model, radius=0., obstruction=0.):
    """Evaluate a Gaussian or top-hat source blurred by stellar PSF and pupil.

    x, width, Gaussian PSF sigma and pupil radius are all pixels; obstruction
    is the inner/outer pupil-radius ratio. Gaussian width is source FWHM;
    top-hat width is full source extent. The multiplicative amplitude is fitted
    separately, so the convolved array need not have peak one.
    """
    shifts,weights=pupil_quadrature(radius,obstruction)
    xx=np.asarray(x)[:,None]-shifts
    if model=='gaussian':
        s=np.hypot(sigma,width/FWHM)
        values=np.exp(-.5*(xx/s)**2)
    elif model=='top-hat':
        values=.5*(erf((xx+width/2)/(np.sqrt(2)*sigma))-erf((xx-width/2)/(np.sqrt(2)*sigma)))
    else:raise ValueError('Unknown source model')
    return values@weights


def crossing_width(x, signal, level, peak=None):
    """Interpolate the connected width about peak at an absolute signal level.

    x and returned width share units (pixels in callers); signal/level are ADU.
    Return NaN for invalid, nonpositive or boundary-truncated components. This
    observed threshold width is distinct from a deconvolved source width.
    """
    if not np.isfinite(signal).all() or len(x)<3:return np.nan
    peak=int(np.argmax(signal)) if peak is None else int(peak)
    if signal[peak]<=level:return np.nan
    left=peak;right=peak
    while left>0 and signal[left]>=level:left-=1
    while right<len(x)-1 and signal[right]>=level:right+=1
    if signal[left]>=level or signal[right]>=level:return np.nan
    lo=np.interp(level,signal[left:left+2],x[left:left+2])
    hi=np.interp(level,signal[right-1:right+1][::-1],x[right-1:right+1][::-1])
    return float(hi-lo)


def fit_profile(offset, profile, stellar_fwhm, radius, obstruction=0., saturated=False, model='auto',plateau_fraction=.8,background_edge_fraction=.8,fit_window_factor=1.5):
    """Return quality/width fields and a forward-model ADU profile, or None.

    offset, stellar_fwhm and geometric pupil radius are pixels; profile is ADU.
    Remove a linear sideband sky, measure connected observed widths, then fit
    local Gaussian/top-hat source convolutions with robust least squares.
    Saturation, weak/truncated signal and poor/marginal fits veto source width.
    Observed widths can survive a saturation veto as affected diagnostics.
    Formal width errors condition on fixed PSF/geometry and omit correlations;
    accepted status does not independently prove correct meteor association.
    """
    if not 0 < background_edge_fraction < 1 or fit_window_factor <= 0:
        raise ValueError('Invalid background sideband or fitting window')
    finite=np.isfinite(profile)
    result=dict(status='incomplete_profile',model='',observed_fwhm_pix=np.nan,
        observed_plateau_width_pix=np.nan,
        threshold_3sigma_width_pix=np.nan,threshold_2sigma_width_pix=np.nan,intrinsic_width_pix=np.nan,
        intrinsic_width_fit_error_pix=np.nan,relative_fit_rms=np.nan,
        center_offset_pix=np.nan,background_adu=np.nan,peak_above_background_adu=np.nan)
    # Both wings and the center are required; no inference across detector edges.
    if not finite.all():return result,None
    edge=np.abs(offset)>background_edge_fraction*max(abs(offset))
    slope,bg=np.polyfit(offset[edge],profile[edge],1)
    signal=profile-bg-slope*offset
    noise=max(1.,float(1.4826*np.median(abs(signal[edge]-np.median(signal[edge])))))
    central=np.flatnonzero(np.abs(offset)<=30)
    peak_index=int(central[np.argmax(signal[central])])
    amp=float(signal[peak_index]);observed=crossing_width(offset,signal,amp/2,peak_index)
    result.update(observed_fwhm_pix=observed,
        observed_plateau_width_pix=crossing_width(offset,signal,plateau_fraction*amp,peak_index),
        threshold_3sigma_width_pix=crossing_width(offset,signal,3*noise,peak_index),
        threshold_2sigma_width_pix=crossing_width(offset,signal,2*noise,peak_index),
        background_adu=float(bg),peak_above_background_adu=amp)
    if saturated:result['status']='saturated_excluded';return result,None
    if amp<8*noise or not np.isfinite(observed):result['status']='low_signal_or_truncated';return result,None
    if not np.isfinite(stellar_fwhm) or stellar_fwhm<=0:result['status']='psf_unavailable';return result,None
    sigma=stellar_fwhm/FWHM
    trials=[]
    for shape in (['gaussian','top-hat'] if model=='auto' else [model]):
        initial=max(.5,np.sqrt(max(.25,observed**2-stellar_fwhm**2)))
        upper=.7*float(np.ptp(offset))
        initial=min(initial,upper*.8)
        def prediction(par):
            """Evaluate the trial ADU profile from amplitude, centre, source width and sky."""
            a,mu,width,b,s=par
            return b+s*offset+a*source_profile(offset-mu,width,sigma,shape,radius,obstruction)
        mu0=float(np.clip(offset[peak_index],-29.,29.))
        initial_amp=amp/max(float(np.max(source_profile(offset-mu0,initial,sigma,shape,radius,obstruction))),1e-6)
        # Fit the PSF-like core, or the plateau plus its edges. Broad diffuse
        # wings must not replace a narrow core with an artificially wide Gaussian.
        fitmask=np.abs(offset-mu0)<=max(8.,min(.8*max(abs(offset)),fit_window_factor*observed))
        try:
            fit=least_squares(lambda par:(prediction(par)[fitmask]-profile[fitmask])/noise,
                [initial_amp,mu0,initial,bg,slope],
                bounds=([0.,-30.,.02,-np.inf,-np.inf],[np.inf,30.,upper,np.inf,np.inf]),
                loss='soft_l1',max_nfev=250,x_scale='jac')
            predicted=prediction(fit.x)
            residual=(profile-predicted)[fitmask]
            rms=float(np.sqrt(np.mean(residual**2)))
            rel=rms/max(amp,1.)
            covariance=np.linalg.pinv(fit.jac.T@fit.jac)*np.sum((residual/noise)**2)/max(1,np.count_nonzero(fitmask)-5)
            width_error=float(np.sqrt(max(0.,covariance[2,2])))
            if fit.success:trials.append((rms,shape,fit.x,width_error,predicted,rel))
        except (ValueError,RuntimeError,np.linalg.LinAlgError):continue
    if not trials:result['status']='fit_failed';return result,None
    _,shape,par,error,predicted,rel=min(trials,key=lambda v:v[0])
    width=float(par[2])
    result.update(model=shape,intrinsic_width_fit_error_pix=error,relative_fit_rms=rel,center_offset_pix=float(par[1]))
    # Formal errors omit correlated interpolation, PSF/range/optical systematics.
    peak_mismatch=abs(predicted[peak_index]-profile[peak_index])/max(amp,1.)
    if rel>.15 or peak_mismatch>.15 or abs(par[1])>29. or width>.98*.7*np.ptp(offset):
        result['status']='poor_model_fit'
    elif width<=max(.1,3*error):result['status']='unresolved_or_marginal'
    else:result.update(status='conditional_width',intrinsic_width_pix=width)
    # The background slope is a local nuisance fit; never extrapolate it into
    # the full wings as if those were modelled emission.
    predicted=predicted.copy()
    predicted[np.abs(offset-mu0)>max(8.,min(.8*max(abs(offset)),fit_window_factor*observed))]=np.nan
    return result,predicted


def extract_profile(hdu, center, normal, offsets, stack, saturation):
    """Return stacked ADU profile, native-support saturation flag and sampled peak.

    center is zero-based (x,y), normal a unit transverse detector vector,
    offsets pixel distances, stack an odd longitudinal sample count. Bilinear
    interpolation and averaging must not hide saturated contributing pixels;
    any contributing support in the whole strip sets the veto.
    """
    tangent=np.array([normal[1],-normal[0]])
    points=center+np.arange(-(stack//2),stack//2+1)[:,None,None]*tangent+offsets[None,:,None]*normal
    xmin=max(0,int(np.floor(points[:,:,0].min()))-2);xmax=min(hdu.shape[1],int(np.ceil(points[:,:,0].max()))+3)
    ymin=max(0,int(np.floor(points[:,:,1].min()))-2);ymax=min(hdu.shape[0],int(np.ceil(points[:,:,1].max()))+3)
    crop=scaled_section(hdu,(slice(ymin,ymax),slice(xmin,xmax)))
    if crop.size==0:return np.full(len(offsets),np.nan),True,np.nan
    xy=[points[:,:,1]-ymin,points[:,:,0]-xmin]
    sampled=map_coordinates(crop,xy,order=1,mode='constant',cval=np.nan,prefilter=False)
    # Test raw interpolation support, before averaging can conceal saturation.
    saturated_support=map_coordinates((crop>=saturation).astype(float),xy,order=1,mode='constant',cval=0,prefilter=False)>0
    profile=np.mean(sampled,axis=0)
    return profile,bool(saturated_support.any()),float(np.nanmax(sampled)) if np.isfinite(sampled).any() else np.nan


def stellar_tiles(hdu, endpoints, saturation, grid=4):
    """Return transverse Gaussian stellar FWHM/count estimates on an image grid.

    Mask saturated ADU before fitting stars in 512-pixel tiles. endpoints define
    the meteor orientation in full-image pixels for projection of stellar
    covariance. Tile medians sample field variation, not a PSF error covariance.
    """
    rows=[]
    for cy in np.linspace(400,hdu.shape[0]-400,grid):
        for cx in np.linspace(400,hdu.shape[1]-400,grid):
            x0=max(0,int(cx)-256);y0=max(0,int(cy)-256)
            tile=scaled_section(hdu,(slice(y0,y0+512),slice(x0,x0+512)))
            tile[tile>=saturation]=np.nan
            width,count=estimate_stellar_fwhm(tile,endpoints[0]-[x0,y0],endpoints[1]-[x0,y0],max_stars=12)
            rows.append(dict(x_pix=cx,y_pix=cy,stellar_fwhm_pix=width,n_stars=count))
    return pd.DataFrame(rows)


def main():
    """Join timed ranges, extract profiles, fit widths and write CSV/JSON/PNG products."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fits');p.add_argument('great_circle_csv');p.add_argument('intersections_csv');p.add_argument('parallax_csv')
    p.add_argument('--output-dir',required=True)
    p.add_argument('--halfwidth',type=int,default=180,help='Transverse profile half-window in full-resolution pixels')
    p.add_argument('--step',type=float,default=60,help='Along-trail diagnostic sample spacing, pixels')
    p.add_argument('--stack',type=int,default=5,help='Odd number of parallel adjacent profiles averaged')
    p.add_argument('--stellar-fwhm',type=float,help='Override stellar cross-track FWHM, pixels')
    p.add_argument('--saturation',type=float,help='Override SATURATE header in scaled image ADU; saturated strips are excluded')
    p.add_argument('--aperture-m',type=float,default=.5,help='ATLAS entrance pupil diameter; default 0.5 m')
    p.add_argument('--obstruction-ratio',type=float,default=0.,help='Inner/outer pupil radius ratio; 0 is an unobscured approximation')
    p.add_argument('--width-definition',choices=['source','plateau'],default='source',help='Primary reported width: fitted intrinsic source, or observed high-level plateau (including saturated diagnostics)')
    p.add_argument('--plateau-fraction',type=float,default=.8,help='Plateau edge level as fraction of background-subtracted peak; default 0.8')
    p.add_argument('--model',choices=['auto','gaussian','top-hat'],default='auto')
    args=p.parse_args()
    if not 0<args.plateau_fraction<1:p.error('Plateau fraction must be between zero and one')
    if args.halfwidth<30 or args.step<=0 or args.stack<1 or args.stack%2!=1 or args.aperture_m<=0 or not 0<=args.obstruction_ratio<1:p.error('Invalid profile or optical settings')
    if args.stellar_fwhm is not None and (not np.isfinite(args.stellar_fwhm) or args.stellar_fwhm<=0):p.error('Invalid stellar FWHM')
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True);stem=Path(args.fits).stem
    circle=pd.read_csv(args.great_circle_csv);timed=pd.read_csv(args.intersections_csv);ranges=pd.read_csv(args.parallax_csv)
    if timed.empty:p.error('No timed intersections')
    for table,timecol in [(timed,'time[s]'),(ranges,'time_s')]:
        table['_key']=pd.to_numeric(table[timecol],errors='raise').round(6)
        if table[['station','_key']].duplicated().any():p.error('Ambiguous station/time range join')
    timed=timed.merge(ranges[['station','_key','range_station2_km']],on=['station','_key'],how='left',validate='one_to_one')
    if not np.isfinite(timed.range_station2_km).all() or (timed.range_station2_km<=0).any():p.error('Missing/invalid ATLAS ranges')
    with fits.open(args.fits,do_not_scale_image_data=True,memmap=True) as hdus:
        hdu=hdus[0];wcs=WCS(hdu.header).celestial
        saturation=args.saturation if args.saturation is not None else hdu.header.get('SATURATE')
        if saturation is None or not np.isfinite(saturation):p.error('A finite --saturation or FITS SATURATE is required')
        positions,length,path=great_circle_pixel_path(wcs,circle,0,args.step)
        x,y,sky=path(positions);curve=np.column_stack((x,y))
        stars=stellar_tiles(hdu,curve[[0,-1]],saturation) if args.stellar_fwhm is None else pd.DataFrame()
        if not stars.empty:stars.to_csv(out/f'{stem}_width_stellar_tiles.csv',index=False)
        valid_stars=stars[np.isfinite(stars.stellar_fwhm_pix)] if not stars.empty else stars
        if args.stellar_fwhm is None and valid_stars.empty:p.error('No reliable stellar PSF; inspect stars or provide --stellar-fwhm')
        target_sky=SkyCoord(timed.gcr_ra_deg.to_numpy()*u.deg,timed.gcr_dec_deg.to_numpy()*u.deg,frame='icrs')
        tx,ty=skycoord_to_pixel(target_sky,wcs,origin=0,mode='all')
        # Densely map target points to image arc length, then sample exactly at their sky coordinates.
        dense_s=np.linspace(0,length,max(1000,int(length*2)));dx,dy,_=path(dense_s)
        target_s=np.array([dense_s[np.argmin((dx-xx)**2+(dy-yy)**2)] for xx,yy in zip(tx,ty)])
        order=np.argsort(target_s)
        if np.any(np.diff(target_s[order])<=0):p.error('Duplicate timed positions on ATLAS arc')
        samples=[]
        for s,xx,yy in zip(positions,x,y):
            inside=target_s.min()<=s<=target_s.max()
            rng=float(np.interp(s,target_s[order],timed.range_station2_km.to_numpy()[order])) if inside else np.nan
            samples.append((s,xx,yy,rng,'along_trail',None))
        for i,(s,xx,yy) in enumerate(zip(target_s,tx,ty)):
            samples.append((s,xx,yy,float(timed.range_station2_km.iloc[i]),'amos_intersection',i))
        offsets=np.arange(-args.halfwidth,args.halfwidth+1,dtype=float)
        rows=[];cross_rows=[];plot_profiles=[]
        for s,xx,yy,rng,kind,index in samples:
            lo=max(0,s-.5);hi=min(length,s+.5);px,py,_=path(np.array([lo,hi]))
            tangent=np.array([px[1]-px[0],py[1]-py[0]]);tangent/=np.linalg.norm(tangent)
            normal=np.array([-tangent[1],tangent[0]])
            center=np.array([xx,yy]);edge_sky=pixel_to_skycoord([xx-normal[0]/2,xx+normal[0]/2],[yy-normal[1]/2,yy+normal[1]/2],wcs,origin=0,mode='all')
            scale=float(edge_sky[0].separation(edge_sky[1]).arcsec)
            if args.stellar_fwhm is not None:psf=args.stellar_fwhm;count=0;psf_spread=np.nan
            else:
                distance=np.hypot(valid_stars.x_pix-xx,valid_stars.y_pix-yy)
                nearest=valid_stars.iloc[np.argsort(distance.to_numpy())[:3]]
                psf=float(nearest.stellar_fwhm_pix.median());count=int(nearest.n_stars.sum())
                psf_spread=float(1.4826*np.median(abs(nearest.stellar_fwhm_pix-psf)))
            radius=args.aperture_m/(2*rng*1000)/(scale/ARCSEC) if np.isfinite(rng) else 0.
            profile,saturated,peak=extract_profile(hdu,center,normal,offsets,args.stack,saturation)
            result,predicted=fit_profile(offsets,profile,psf,radius,args.obstruction_ratio,saturated,args.model,args.plateau_fraction)
            if not np.isfinite(rng) and result['status']=='conditional_width':
                result['status']='range_unavailable';result['intrinsic_width_pix']=np.nan
            width=result['intrinsic_width_pix'];angle=width*scale/ARCSEC
            row=dict(sample_kind=kind,along_pix=s,x_pix=xx,y_pix=yy,range_atlas_km=rng,
                range_source='exact_matched_trajectory' if kind=='amos_intersection' else ('interpolated_between_AMOS_positions' if np.isfinite(rng) else 'unavailable'),
                local_scale_arcsec_per_pix=scale,stellar_fwhm_pix=psf,stellar_psf_tile_scatter_pix=psf_spread,stellar_n_stars=count,
                saturated=saturated,saturation_adu=saturation,peak_sampled_adu=peak,defocus_outer_radius_pix=radius,
                defocus_full_extent_arcsec=2*radius*scale,**result,
                intrinsic_width_arcsec=width*scale,conditional_luminous_width_m=2*rng*1000*np.tan(angle/2) if np.isfinite(angle) else np.nan,
                observed_fwhm_arcsec=result['observed_fwhm_pix']*scale,
                frame=np.nan,time_utc='')
            plateau=result['observed_plateau_width_pix']
            plateau_angle=plateau*scale/ARCSEC
            plateau_m=2*rng*1000*np.tan(plateau_angle/2) if np.isfinite(rng) and np.isfinite(plateau_angle) else np.nan
            plateau_broad=bool(np.isfinite(plateau) and plateau>3*psf)
            row.update(plateau_fraction=args.plateau_fraction,
                observed_plateau_width_arcsec=plateau*scale,
                observed_plateau_equivalent_m=plateau_m,plateau_broad_relative_to_psf=plateau_broad,
                reported_width_definition=('observed_plateau' if args.width_definition=='plateau' else 'intrinsic_source'),
                reported_width_pix=(plateau if args.width_definition=='plateau' else width),
                reported_width_arcsec=(plateau*scale if args.width_definition=='plateau' else width*scale),
                reported_width_m=(plateau_m if args.width_definition=='plateau' else row['conditional_luminous_width_m']),
                reported_width_quality=(('saturation_affected_observed' if saturated else ('observed_broad_plateau' if plateau_broad else 'observed_high_level_width_not_broad_plateau')) if args.width_definition=='plateau' else result['status']))
            if index is not None:
                row.update(frame=int(timed.fno_source.iloc[index]),time_utc=timed.time_utc.iloc[index])
                plot_profiles.append((row,offsets.copy(),profile.copy(),predicted))
                for j in range(len(offsets)):
                    cross_rows.append(dict(frame=row['frame'],offset_pix=offsets[j],intensity_adu=profile[j],model_adu=predicted[j] if predicted is not None else np.nan,saturated_excluded=saturated))
            rows.append(row)
    measurements=pd.DataFrame(rows)
    measurements.to_csv(out/f'{stem}_trail_widths.csv',index=False)
    intersections=measurements[measurements.sample_kind=='amos_intersection']
    intersections.to_csv(out/f'{stem}_width_at_amos.csv',index=False)
    if args.width_definition=='plateau':
        intersections[['frame','time_utc','range_atlas_km','plateau_fraction','observed_plateau_width_pix','observed_plateau_width_arcsec','observed_plateau_equivalent_m','saturated','plateau_broad_relative_to_psf','reported_width_quality']].to_csv(out/f'{stem}_plateau_width_at_amos.csv',index=False)
    pd.DataFrame(cross_rows).to_csv(out/f'{stem}_width_cross_sections.csv',index=False)
    metadata=dict(inputs={k:str(getattr(args,k)) for k in ['fits','great_circle_csv','intersections_csv','parallax_csv']},
        settings=vars(args),saturation_adu=float(saturation),defocus_reference=PAPER,
        obstruction_assumption='User-supplied annular pupil; default zero obstruction is an approximation, not validated ATLAS optics',
        width_definitions={'gaussian':'intrinsic Gaussian FWHM','top-hat':'intrinsic top-hat full width','plateau':'observed connected width at plateau_fraction of background-subtracted peak; saturation affected, not an intrinsic source estimate','threshold':'observed connected width at background + 3 local MAD sigma'},
        limitations=['Conditional optical emission width; not solid body diameter','Long exposure integrates head, wake and any persistent emission',
          'Empirical stellar Gaussian PSF may depend on field position and brightness','Range, PSF and optical-model uncertainties not propagated',
          'Gaussian fits describe the local core; threshold widths describe broader emission',
          'Finite-distance kernel assumes infinity focus; obstruction and pupil illumination require instrument validation',
          'Formal fit errors omit interpolation correlations','SATURATE is a header-based conservative detector-quality veto; no recovery from unsaturated wings'])
    (out/f'{stem}_width_metadata.json').write_text(json.dumps(metadata,indent=2))
    plot_results(measurements,plot_profiles,out,stem)
    print(intersections[['frame','status','observed_fwhm_pix','observed_fwhm_arcsec','range_atlas_km','reported_width_definition','reported_width_m','reported_width_quality']].to_string(index=False))
    print('Saved width products:',out)


def plot_results(table,profiles,out,stem):
    """Plot observed/source-width diagnostics and selected frame cross-sections."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,layout='constrained')
    along=table[table.sample_kind=='along_trail'];timed=table[table.sample_kind=='amos_intersection']
    axes[0].plot(along.along_pix,along.observed_fwhm_pix,color='#6f747a',label='Observed FWHM (diagnostic)')
    axes[0].plot(along.along_pix,along.observed_plateau_width_pix,color='#b56b1d',label='Observed plateau edge width')
    axes[0].plot(along.along_pix,along.stellar_fwhm_pix,color='#168984',label='Stellar PSF FWHM')
    sat=along[along.saturated];axes[0].scatter(sat.along_pix,sat.observed_fwhm_pix,color='#c44536',s=12,label='Saturation threshold exceeded; excluded')
    axes[0].scatter(timed.along_pix,timed.observed_fwhm_pix,facecolors='none',edgecolors='black',s=55,label='AMOS-timed positions')
    for _,row in timed.iterrows():axes[0].annotate(str(int(row.frame)),(row.along_pix,row.observed_fwhm_pix),xytext=(0,6),textcoords='offset points',fontsize=8)
    axes[0].set_ylabel('Full-resolution pixels');axes[0].legend(fontsize=8);axes[0].set_title(stem+' transverse widths')
    for model,color in [('gaussian','#0072b2'),('top-hat','#ba721a')]:
        subset=along[along.model==model]
        axes[1].scatter(subset.along_pix,subset.conditional_luminous_width_m,s=12,color=color,label=model+' source; conditional')
    if timed.reported_width_definition.eq('observed_plateau').any():
        axes[1].plot(along.along_pix,along.observed_plateau_equivalent_m,color='#b56b1d',label='Observed plateau equivalent size; not intrinsic')
        axes[1].scatter(timed.along_pix,timed.observed_plateau_equivalent_m,color='#b56b1d',marker='D',s=35,label='Timed plateau equivalents')
    axes[1].scatter(timed.along_pix,timed.conditional_luminous_width_m,s=55,marker='x',color='black',label='AMOS intersections')
    axes[1].set_ylabel('Transverse size [m]; see definition');axes[1].set_xlabel('Distance along measured ATLAS arc [pixels]');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(out/f'{stem}_trail_widths.png',dpi=160);plt.close(fig)
    n=len(profiles);fig,axes=plt.subplots(int(np.ceil(n/2)),2,figsize=(13,3.2*int(np.ceil(n/2))),squeeze=False,layout='constrained')
    for ax,(row,x,y,model) in zip(axes.flat,profiles):
        ax.plot(x,y,color='#333333',lw=1,label='Measured cross-section')
        if model is not None:
            ax.plot(x,model,color='#0072b2',lw=1.7,label=row['model']+' + PSF + defocus (fit window)')
            inset=ax.inset_axes([.06,.48,.34,.40])
            inset.plot(x,y,color='#333333',lw=1)
            inset.plot(x,model,color='#0072b2',lw=1.2)
            center=row['center_offset_pix'];extent=max(8.,row['observed_fwhm_pix']*1.5)
            inset.set_xlim(center-extent,center+extent)
            inset.set_ylim(0.,1.15*np.nanmax(y))
            inset.tick_params(labelsize=6);inset.set_title('Core fit',fontsize=7)
        if row['saturation_adu']<1.25*np.nanmax(y):
            ax.axhline(row['saturation_adu'],color='#c44536',ls='--',label='Header saturation threshold')
        ax.set_ylim(min(0.,float(np.nanmin(y))),1.25*float(np.nanmax(y)))
        ax.set_title(f"Frame {int(row['frame'])} | {row['status']}\nFWHM {row['observed_fwhm_pix']:.2f} px = {row['observed_fwhm_arcsec']:.2f} arcsec",fontsize=10)
        plateau=row['observed_plateau_width_pix']
        fraction=row['plateau_fraction']
        if np.isfinite(plateau):
            ax.text(.98,.93,f'Plateau {100*fraction:.0f}%: {plateau:.2f} px = {row["observed_plateau_width_arcsec"]:.2f} arcsec\nEquivalent {row["observed_plateau_equivalent_m"]:.2f} m (observed)',transform=ax.transAxes,ha='right',va='top',fontsize=7,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        ax.set_xlabel('Transverse offset [pixels]');ax.set_ylabel('Scaled image ADU');ax.legend(fontsize=7);ax.grid(alpha=.15)
    for ax in list(axes.flat)[n:]:ax.set_visible(False)
    fig.savefig(out/f'{stem}_width_at_amos_profiles.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
