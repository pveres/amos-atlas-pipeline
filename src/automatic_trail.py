"""Detect long meteor candidates and measure full-resolution trail astrometry.

Algorithm: subtract a smooth background in a strided preview, rank supported
probabilistic-Hough segments, refine their curved ridges with robust polynomial
fits, then fit transverse profiles in a full-resolution image crop. Accepted
centroids are transformed through the distorted FITS WCS to ICRS and passed to
fit_meteor_great_circle.py. Hough coordinates themselves are not astrometry.

Image coordinates and lengths are zero-based detector pixels; sky angles are
degrees. FITS slices are explicitly scaled to ADU without copying the whole
image. Optional great-circle extensions inspect faint signal; they add neither
accepted centroids nor independently timed observations. Invoke through
meteor_trail_astrometry_adaptive.py; see docs/SCRIPTS.md for the processing order.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates, binary_closing
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import wcs_to_celestial_frame, skycoord_to_pixel
from astropy.coordinates import SkyCoord
import astropy.units as units


def scaled_section(hdu, key):
    """Read a raw FITS slice as float32 ADU, applying BSCALE/BZERO and BLANK.

    The HDU must have been opened with do_not_scale_image_data=True to avoid
    applying the scaling twice. key is a NumPy-compatible image slice.
    """
    raw = hdu.data[key]
    result = np.array(raw, dtype=np.float32)
    blank = hdu.header.get('BLANK')
    bad = (raw == blank) if blank is not None else None
    result *= float(hdu.header.get('BSCALE', 1.))
    result += float(hdu.header.get('BZERO', 0.))
    if bad is not None:
        result[bad] = np.nan
    return result


def robust_polynomial(t, offset, degree=2):
    """Fit offset(t) with four rounds of robust residual rejection.

    t and offset share finite samples (detector pixels in the ridge callers).
    Return a NumPy Polynomial and retained-sample mask; reject undersampled fits.
    The mask is a ridge-consistency selection, not a calibrated probability.
    """
    good = np.isfinite(t) & np.isfinite(offset)
    if np.count_nonzero(good) < degree + 3:
        raise ValueError('Too few ridge samples to refine the detected trail')
    for _ in range(4):
        poly = np.polynomial.Polynomial.fit(t[good], offset[good], degree)
        residual = offset - poly(t)
        median = np.median(residual[good])
        sigma = 1.4826*np.median(np.abs(residual[good] - median))
        keep = np.isfinite(residual) & (np.abs(residual-median) <= max(1., 4*sigma))
        if np.count_nonzero(keep) < degree + 3:
            break
        good = keep
    return poly, good


def detect_trails(preview, *, min_length_fraction=.12, threshold_sigma=4., minimum_length=0):
    """Return ranked, continuously supported Hough candidates in preview pixels.

    min_length_fraction and minimum_length constrain preview length. Remove
    smooth background, threshold by robust scatter, compare support with control
    strips and fit polynomial ridge offsets. Candidate scores rank coverage
    times length, not physical brightness or association probability.
    """
    data = np.asarray(preview, dtype=np.float32)
    finite = np.isfinite(data)
    if not np.any(finite):
        raise ValueError('Image has no finite pixels')
    filled = np.where(finite, data, np.median(data[finite]))
    residual = filled - cv2.GaussianBlur(filled, (0, 0), 15.)
    median = np.median(residual[finite])
    sigma = 1.4826*np.median(np.abs(residual[finite]-median))
    if sigma <= 0:
        sigma = float(np.std(residual[finite]))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('No measurable image contrast')
    binary = (finite & (residual > median+threshold_sigma*sigma)).astype(np.uint8)
    margin = max(8, int(.015*min(binary.shape)))
    binary[:margin] = 0; binary[-margin:] = 0
    binary[:, :margin] = 0; binary[:, -margin:] = 0
    minimum = max(30, int(min_length_fraction*max(binary.shape)), int(minimum_length))
    cv2.setRNGSeed(0)
    segments = cv2.HoughLinesP(binary*255, 1., np.pi/1800.,
        threshold=max(20, minimum//3), minLineLength=minimum, maxLineGap=max(5, minimum//10))
    if segments is None:
        raise ValueError('No sufficiently long bright streak found; use --manual or adjust detection limits')
    segments = segments[:, 0, :].astype(float)
    lengths = np.linalg.norm(segments[:, 2:]-segments[:, :2], axis=1)
    yy, xx = np.nonzero(binary)
    foreground = np.column_stack((xx, yy)).astype(float)
    candidates = []
    for i in np.argsort(-lengths):
        origin = (segments[i, :2]+segments[i, 2:])/2
        direction = (segments[i, 2:]-segments[i, :2])/lengths[i]
        if direction[1] < 0 or (direction[1] == 0 and direction[0] < 0):
            direction *= -1
        normal = np.array([-direction[1], direction[0]])
        if any(abs(np.dot(direction, c['direction'])) > np.cos(np.deg2rad(2.))
               and abs(np.dot(origin-c['origin'], c['normal'])) < 14. for c in candidates):
            continue
        delta = foreground-origin
        t = delta@direction
        offset = delta@normal
        near = np.abs(offset) < 14.
        if np.count_nonzero(near) < minimum:
            continue
        # Require distributed support along the feature, not integrated flux.
        bin_width = 4.
        lo = math.floor(np.min(t[near])/bin_width)*bin_width
        index = np.floor((t[near]-lo)/bin_width).astype(int)
        counts = np.bincount(index)
        # Estimate false support from adjacent strips, not from the meteor:
        # otherwise its own bright central section raises the endpoint cut.
        controls=(np.abs(offset-40.)<14.) | (np.abs(offset+40.)<14.)
        control_index=np.floor((t[controls]-lo)/bin_width).astype(int)
        control_index=control_index[(control_index>=0)&(control_index<len(counts))]
        control_counts=np.bincount(control_index,minlength=len(counts))/2.
        med = np.median(control_counts)
        noise = 1.4826*np.median(np.abs(control_counts-med))
        occupied = counts >= max(3., med+4*noise)
        occupied = binary_closing(occupied, structure=np.ones(5))
        edges = np.diff(np.r_[False, occupied, False].astype(int))
        runs = [(a,b) for a,b in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1))
                if (b-a)*bin_width >= minimum]
        if not runs:
            continue
        a,b = max(runs, key=lambda pair: pair[1]-pair[0])
        t0, t1 = lo+a*bin_width, lo+b*bin_width
        centers_t=[]; centers_offset=[]
        for start in np.arange(t0,t1,bin_width):
            use=near & (t>=start) & (t<start+bin_width)
            if np.count_nonzero(use)>=3:
                centers_t.append(start+bin_width/2)
                centers_offset.append(float(np.median(offset[use])))
        if len(centers_t)<10:
            continue
        poly, good=robust_polynomial(np.array(centers_t),np.array(centers_offset))
        coverage=len(centers_t)/max(1.,(t1-t0)/bin_width)
        if coverage<.55:
            continue
        candidates.append(dict(origin=origin,direction=direction,normal=normal,
            start=t0,end=t1,polynomial=poly,coverage=coverage,
            score=float((t1-t0)*coverage)))
        if len(candidates)>=20:
            break
    if not candidates:
        raise ValueError('Hough features lack a long, continuously supported trail')
    candidates.sort(key=lambda c:c['score'],reverse=True)
    return candidates


def run_automatic(fits_path, *, output_dir='.', preview_size=2048, sample_step=4.,
                  candidate_index=0, min_length_fraction=.12, threshold_sigma=4., min_length_pixels=2000.,
                  profile_model='adaptive', stellar_fwhm=None, flat_max_halfwidth=55.,
                  gaussian_fitter=None, flat_fitter=None,extend_pixels=0.,extension_step=20.,extension_stack=9):
    """Write centroid CSVs, an ICRS GCR fit, diagnostics and a detection report.

    fits_path supplies celestial WCS and image data; lengths/sample steps are
    full-resolution pixels except preview_size. Select candidate_index from
    ranked features and fit Gaussian/flat-top transverse profiles. Return the
    report dict; optional extensions remain diagnostic-only. No timed or
    calibrated photometric observations are created.
    """
    if preview_size<128 or sample_step<=0 or not np.isfinite(sample_step):
        raise ValueError('Preview size must be >=128 and sample step finite and positive')
    if not np.isfinite(min_length_pixels) or min_length_pixels<=0:
        raise ValueError('Minimum trail length must be finite and positive')
    if not 0<min_length_fraction<=1 or threshold_sigma<=0 or not np.isfinite(threshold_sigma):
        raise ValueError('Detection length fraction must be in (0,1] and threshold finite and positive')
    if not np.isfinite(extend_pixels) or extend_pixels<0:
        raise ValueError('Extension length must be finite and nonnegative')
    if extend_pixels and (not np.isfinite(extension_step) or extension_step<=0 or extension_stack<1 or extension_stack%2!=1):
        raise ValueError('Extension step must be positive and stack a positive odd integer')
    if gaussian_fitter is None or flat_fitter is None:
        from meteor_trail_astrometry_adaptive import fit_core_gaussian_cross_track,fit_flat_top_cross_track
        gaussian_fitter=gaussian_fitter or fit_core_gaussian_cross_track
        flat_fitter=flat_fitter or fit_flat_top_cross_track
    if profile_model not in {'adaptive','gaussian','flat-top'}:
        raise ValueError('Unknown profile model')
    if stellar_fwhm is not None and (not np.isfinite(stellar_fwhm) or stellar_fwhm<=0):
        raise ValueError('Stellar FWHM must be finite and positive')
    started=time.perf_counter()
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    name=Path(fits_path).name
    for suffix in ['.fz','.fits','.fit','.FITS','.FIT']:
        if name.endswith(suffix):name=name[:-len(suffix)]
    base=output/name
    with fits.open(fits_path,memmap=True,do_not_scale_image_data=True) as hdul:
        hdu=next((h for h in hdul if len(h.shape or ())==2),None)
        if hdu is None:
            raise ValueError('FITS contains no 2-D image')
        height,width=hdu.shape
        stride=max(1,math.ceil(max(height,width)/preview_size))
        preview=scaled_section(hdu,(slice(None,None,stride),slice(None,None,stride)))
        candidates=detect_trails(preview,min_length_fraction=min_length_fraction,threshold_sigma=threshold_sigma,minimum_length=math.ceil(min_length_pixels/stride))
        if not 0<=candidate_index<len(candidates):
            raise ValueError(f'Candidate index must be between 0 and {len(candidates)-1}')
        candidate=candidates[candidate_index]
        c=candidate['origin']*stride;v=candidate['direction'];normal=candidate['normal']
        along=np.arange(candidate['start']*stride,candidate['end']*stride,sample_step)
        predicted_offset=candidate['polynomial'](along/stride)*stride
        xy=c+along[:,None]*v+predicted_offset[:,None]*normal
        half=60
        xmin=max(0,int(np.floor(xy[:,0].min()-half-4)));xmax=min(width,int(np.ceil(xy[:,0].max()+half+4)))
        ymin=max(0,int(np.floor(xy[:,1].min()-half-4)));ymax=min(height,int(np.ceil(xy[:,1].max()+half+4)))
        crop=scaled_section(hdu,(slice(ymin,ymax),slice(xmin,xmax)))
        wcs=WCS(hdu.header).celestial
    if not wcs.has_celestial:
        raise ValueError('A celestial WCS is required for automatic meteor astrometry')
    print(f'Hough: {len(candidates)} distinct long features; candidate {candidate_index}; preview {preview.shape}, stride {stride}',flush=True)
    print(f'Full-resolution crop {crop.shape}; {len(along)} profile samples',flush=True)
    offsets=np.arange(-half,half+1,dtype=float)
    points=xy[:,None,:]+offsets[None,:,None]*normal
    profiles=map_coordinates(crop,[points[:,:,1]-ymin,points[:,:,0]-xmin],order=1,mode='constant',cval=np.nan,prefilter=False)
    rows=[]
    for i,profile in enumerate(profiles):
        selected_model=profile_model
        valid=False;fwhm=np.nan;fit_rms=np.nan;flat_width=np.nan
        if profile_model in {'gaussian','adaptive'}:
            core_profile=profile.copy()
            core_profile[np.abs(offsets)>24]=np.nan
            fwhm,mu,sigma,bg,amp,snr=gaussian_fitter(core_profile)
            valid=np.isfinite([fwhm,mu,snr]).all() and 1<=fwhm<=8 and abs(mu)<19
            selected_model='gaussian'
        if profile_model=='flat-top' or (profile_model=='adaptive' and not valid):
            flat_width,mu,sigma,bg,amp,snr,fit_rms=flat_fitter(profile,
                max_halfwidth=flat_max_halfwidth,
                psf_sigma=stellar_fwhm/2.354820045 if stellar_fwhm else None)
            valid=np.isfinite([flat_width,mu,snr,fit_rms,amp]).all() and amp>0 and 0<=flat_width<=2*flat_max_halfwidth and abs(mu)<8 and fit_rms/amp<.35
            fwhm=np.nan
            selected_model='flat-top'
        point=xy[i]+float(mu)*normal
        rows.append(dict(sample_index=i,along_t_pix=along[i],x_pix=point[0],y_pix=point[1],
            profile_model=selected_model,profile_center_raw_pix=mu,core_fwhm_raw_pix=fwhm,
            amplitude=amp,background=bg,snr=snr,flat_width_raw_pix=flat_width,
            flat_fit_rms_adu=fit_rms,flat_psf_sigma_pix=sigma if selected_model=='flat-top' else np.nan,profile_valid=bool(valid)))
    table=pd.DataFrame(rows)
    fit_good=table.profile_valid.to_numpy()
    if fit_good.sum()<20:
        raise ValueError(f'Only {fit_good.sum()} valid local fits; no reliable automatic ridge')
    measured_offset=(table.x_pix.to_numpy()-c[0])*normal[0]+(table.y_pix.to_numpy()-c[1])*normal[1]
    measured_offset[~fit_good]=np.nan
    _,smooth_good=robust_polynomial(along,measured_offset,degree=3)
    good=fit_good & smooth_good
    table['accepted']=good
    table.to_csv(str(base)+'_meteor_profile_candidates.csv',index=False)
    coverage=float(good.sum()/len(good))
    extent=float(np.ptp(along[good])/np.ptp(along)) if good.any() else 0.
    measured_length=float(np.ptp(along[good])) if good.any() else 0.
    if good.sum()<20 or coverage<.3 or extent<.65 or measured_length<min_length_pixels:
        raise ValueError(f'Automatic ridge fails coverage checks: {good.sum()} accepted, coverage={coverage:.2f}, extent={extent:.2f}')
    accepted=table.loc[good].copy()
    # all_pix2world retains FITS distortion behavior; explicitly transform its frame.
    ra,dec=wcs.all_pix2world(accepted.x_pix.to_numpy(),accepted.y_pix.to_numpy(),0)
    sky=SkyCoord(ra*units.deg,dec*units.deg,frame=wcs_to_celestial_frame(wcs)).icrs
    accepted['ra_deg']=sky.ra.deg;accepted['dec_deg']=sky.dec.deg
    accepted['coordinate_frame']='ICRS'
    astrometry=str(base)+'_meteor_astrometry.csv';accepted.to_csv(astrometry,index=False)
    great_circle=str(base)+'_meteor_great_circle_radec.csv'
    residuals=str(base)+'_meteor_great_circle_residuals.csv'
    subprocess.run([sys.executable,str(Path(__file__).with_name('fit_meteor_great_circle.py')),
        astrometry,'--input-frame','icrs','--output',great_circle,'--residuals',residuals],check=True)
    report=dict(input=str(fits_path),mode='automatic',preview_stride=stride,
        candidate_index=candidate_index,candidate_count=len(candidates),
        candidates=[dict(score=x['score'],coverage=x['coverage'],
            start_pixel=(x['origin']*stride+x['start']*stride*x['direction']+x['polynomial'](x['start'])*stride*x['normal']).tolist(),
            end_pixel=(x['origin']*stride+x['end']*stride*x['direction']+x['polynomial'](x['end'])*stride*x['normal']).tolist()) for x in candidates],
        sample_step_pix=sample_step,accepted_centroids=int(good.sum()),profile_samples=len(good),
        accepted_fraction=coverage,along_extent_fraction=extent,minimum_trail_length_pix=min_length_pixels,measured_length_pix=measured_length,
        crop_shape=list(crop.shape),output_frame='ICRS',stellar_fwhm_pix=stellar_fwhm,
        flat_psf_source='supplied' if stellar_fwhm else 'free_fit',
        accepted_profile_models=accepted.profile_model.value_counts().to_dict(),
        elapsed_seconds_before_plot=time.perf_counter()-started)
    extended_path=None
    if extend_pixels:
        from endpoint_diagnostics import diagnose_endpoints
        report['endpoint_diagnostics'],extended_path=diagnose_endpoints(fits_path,pd.read_csv(great_circle),base,
            extension_pixels=extend_pixels,step_pixels=extension_step,stack_size=extension_stack)
        print('Endpoint diagnostics: '+report['endpoint_diagnostics']['diagnostic_plot'],flush=True)
    _plot(preview,stride,crop,(xmin,xmax,ymin,ymax),wcs,accepted,pd.read_csv(great_circle),str(base)+'_atlas_overlay.png',extended_path=extended_path)
    report['elapsed_seconds']=time.perf_counter()-started
    Path(str(base)+'_automatic_detection.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Automatic extraction: {good.sum()}/{len(good)} accepted; length={measured_length:.0f} pixels; {report["elapsed_seconds"]:.2f} seconds',flush=True)
    print(f'Astrometry: {astrometry}\nGreat circle: {great_circle}\nOverlay: {base}_atlas_overlay.png',flush=True)
    return report


def _plot(preview,stride,crop,bounds,wcs,accepted,great_circle,path,extended_path=None):
    """Save a headless full-image/crop overlay in zero-based detector pixels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from astropy.visualization import ImageNormalize,ZScaleInterval,AsinhStretch
    sky=SkyCoord(great_circle.ra_deg.to_numpy()*units.deg,great_circle.dec_deg.to_numpy()*units.deg,frame='icrs')
    gx,gy=skycoord_to_pixel(sky,wcs,origin=0,mode='all')
    fig,axes=plt.subplots(1,2,figsize=(14,7),constrained_layout=True)
    norm=ImageNormalize(preview[np.isfinite(preview)],interval=ZScaleInterval(),stretch=AsinhStretch())
    xmin,xmax,ymin,ymax=bounds
    crop_stride=max(1,math.ceil(max(crop.shape)/1600))
    for ax,data,extent,title in zip(axes,[preview,crop[::crop_stride,::crop_stride]],
            [(-.5,preview.shape[1]*stride-.5,-.5,preview.shape[0]*stride-.5),
             (xmin-.5,xmax-.5,ymin-.5,ymax-.5)],['Full image; automatic detection','Full-resolution local fits (display downsampled)']):
        ax.imshow(data,origin='lower',cmap='gray',norm=norm,extent=extent)
        if extended_path is not None:
            ax.plot(extended_path.x_pix,extended_path.y_pix,color='orange',ls='--',lw=1.2,label='Diagnostic extension (not measured astrometry)')
        ax.plot(gx,gy,color='cyan',lw=1.2,label='Great circle through measured sky positions')
        ax.scatter(accepted.x_pix,accepted.y_pix,s=2,c='red',alpha=.6,label='Local fitted centroids')
        ax.set_xlim(extent[0],extent[1]);ax.set_ylim(extent[2],extent[3])
        ax.set_title(title);ax.set_xlabel('FITS x pixel (zero-based)');ax.set_ylabel('FITS y pixel (zero-based)')
        ax.legend(fontsize=7)
    fig.savefig(path,dpi=140);plt.close(fig)
