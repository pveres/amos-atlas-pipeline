#!/usr/bin/env python3
"""Measure signed ATLAS trail flux and c-band magnitudes using XML angular rates.

Sample a transverse strip through each WCS-mapped GCR position, fit a clipped
linear sky in its outer sidebands, and sum inside fixed or adaptive apertures.
Flux is ADU per one-pixel longitudinal slice. With local scale p in arcsec/pixel
and angular speed omega in degrees/s, t_dwell = p / (3600 omega) seconds and
m_c = MAGZPT - 2.5 log10(F / t_dwell). The FITS MAGZPT count-rate convention is
checked explicitly; c is the ATLAS cyan passband on its header calibration.

Rates come from finite differences of unprojected ATLAS-view XML directions,
interpolated at frames and along the registered arc. This baseline assigns no
rate outside that arc; estimates beyond the timed arc are not part of this public stage. Saturated support suppresses reported magnitudes; no saturated-flux,
total-aperture or persistent-emission recovery is performed. Historic *_ab CSV
column names are retained for compatibility and contain native c-band values;
an optional nominal V conversion is available in photometric_bands.py.

Run with --adaptive --step 1 after the width/XML-position reductions; see
docs/SCRIPTS.md for prerequisites and output paths.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/meteor-photometry-mpl')
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from automatic_trail import scaled_section
from endpoint_diagnostics import great_circle_pixel_path
from meteor_angular_velocity import intervals


def subtract_background(offset,profile,edge_fraction=.8):
    """Return sky-subtracted ADU samples and fitted central ADU background.

    offset is transverse pixels and profile the interpolated strip. Fit a line
    in outer sidebands with up to three MAD-clipping iterations. Fewer than ten
    finite sideband samples return NaNs; no flux clipping/substitution is done.
    """
    side=(abs(offset)>edge_fraction*max(abs(offset)))&np.isfinite(profile)
    if side.sum()<10: return np.full(len(profile),np.nan),np.nan
    keep=side.copy()
    for _ in range(3):
        slope,bg=np.polyfit(offset[keep],profile[keep],1)
        residual=profile-(bg+slope*offset)
        noise=max(1.,float(1.4826*np.median(abs(residual[keep]-np.median(residual[keep])))))
        new=side&(abs(residual)<3*noise)
        if new.sum()<10:break
        keep=new
    return residual,float(bg)


def magnitude(flux,seconds,zp):
    """Return zp - 2.5 log10(flux/seconds), or NaN for invalid/nonpositive input.

    flux is integrated ADU for a slice, seconds its adopted dwell/exposure time,
    and zp a calibrated ADU/s zero point. The caller determines passband (c here).
    This function alone applies no trailing, extinction or colour correction.
    """
    return float(zp-2.5*np.log10(flux/seconds)) if np.isfinite(flux) and flux>0 and np.isfinite(seconds) and seconds>0 else np.nan


def extract(hdu,center,normal,offset,saturation):
    """Return a bilinear transverse ADU cut and per-sample saturation-support mask.

    hdu must be raw/unscaled; center is zero-based (x,y), normal a unit detector
    vector, offset distances pixels and saturation an ADU threshold. Out-of-image
    samples are NaN. Test contributing native support before interpolation can
    conceal detector clipping.
    """
    xy=center+offset[:,None]*normal
    xmin=max(0,int(np.floor(xy[:,0].min()))-2);xmax=min(hdu.shape[1],int(np.ceil(xy[:,0].max()))+3)
    ymin=max(0,int(np.floor(xy[:,1].min()))-2);ymax=min(hdu.shape[0],int(np.ceil(xy[:,1].max()))+3)
    crop=scaled_section(hdu,(slice(ymin,ymax),slice(xmin,xmax)))
    if not crop.size:return np.full(len(offset),np.nan),np.zeros(len(offset),bool)
    points=[xy[:,1]-ymin,xy[:,0]-xmin]
    profile=map_coordinates(crop,points,order=1,mode='constant',cval=np.nan,prefilter=False)
    sat=map_coordinates((crop>=saturation).astype(float),points,order=1,mode='constant',cval=0,prefilter=False)>0
    return profile,sat


def adaptive_halfwidth(widths,s,event):
    """Return an integer-valued half-aperture in pixels from observed widths.

    Median-filter seven valid width samples, interpolate at arc position s,
    and use +/-6 observed Gaussian-equivalent sigma for faint events. Event
    0785 instead encloses half the larger observed plateau/FWHM plus stellar
    wing padding. These are finite extraction radii, not intrinsic source sizes.
    """
    def local(column,low,high):
        """Interpolate a seven-sample rolling median of valid observed width-table values."""
        g=widths[['along_pix',column]].dropna().sort_values('along_pix')
        g=g[g[column].between(low,high)]
        if len(g)<2:raise ValueError('Insufficient valid measured widths for adaptive aperture')
        values=g[column].rolling(7,center=True,min_periods=1).median()
        return float(np.interp(s,g.along_pix,values))
    fwhm=local('observed_fwhm_pix',1.,200. if event=='0785' else 20.)
    if event!='0785':return float(np.ceil(6*fwhm/2.354820045))
    plateau=local('observed_plateau_width_pix',.1,200.)
    stellar=local('stellar_fwhm_pix',.5,10.)
    # Enclose both the observed plateau and its half-maximum wings, plus padding.
    return float(np.ceil(.5*max(plateau,fwhm)+max(12.,6*stellar/2.354820045)))


def run(root,event,step,adaptive=False):
    """Measure one event and write raw photometry tables, metadata and diagnostic plot.

    root is the repository path, event a supported event folder, step the
    longitudinal spacing in pixels. adaptive selects width-dependent apertures
    instead of seven fixed choices. Return the combined sample DataFrame;
    native c-band columns retain historic *_ab names for file compatibility.
    """
    folder=root/'outputs'/event;metadata=next((folder/'widths').glob('*_width_metadata.json'))
    meta=json.loads(metadata.read_text());stem=Path(meta['inputs']['fits']).stem
    measured=pd.read_csv(folder/'widths'/f'{stem}_width_at_amos.csv')
    width_table=pd.read_csv(folder/'widths'/f'{stem}_trail_widths.csv')
    width_table=width_table[width_table.sample_kind=='along_trail']
    xml=pd.read_csv(folder/f'{stem}_amos_xml_positions_ICRS.csv')
    if not xml.coordinate_frame.eq('ICRS').all() or xml.station.nunique()!=1:raise ValueError('Expected one station in ICRS')
    velocity=intervals(xml,'time_s','corrected_ra_deg','corrected_dec_deg',event,'atlas',int(xml.station.iloc[0]))
    # Rates interpolated at measured frame times, then along the registered arc.
    xt=xml.set_index('frame').time_s
    frame_times=np.array([xt.loc[int(f)] for f in measured.frame])
    frame_rates=np.interp(frame_times,velocity.mid_time_s,velocity.angular_speed_deg_s)
    order=np.argsort(measured.along_pix.to_numpy());ss=measured.along_pix.to_numpy()[order];rates=frame_rates[order]
    if np.any(np.diff(ss)<=0):raise ValueError('Duplicate registered arc locations')
    out=folder/('photometry_adaptive' if adaptive else 'photometry');out.mkdir(exist_ok=True);rows=[]
    with fits.open(root/meta['inputs']['fits'],do_not_scale_image_data=True,memmap=True) as hdus:
        hdu=hdus[0];header=hdu.header
        # No fallback zero point: require explicit calibrated count-rate convention.
        zp=float(header['MAGZPT']);exposure=float(header['EXPTIME']);satlevel=float(header['SATURATE'])
        if 'ADU/dt' not in header.comments['MAGZPT']:raise ValueError('Unverified zero-point flux convention')
        wcs=WCS(header).celestial
        circle=pd.read_csv(root/meta['inputs']['great_circle_csv'])
        samples,length,path=great_circle_pixel_path(wcs,circle,0,step)
        sample_rows=[(s,None) for s in samples]+[(r.along_pix,r) for _,r in measured.iterrows()]
        offset=np.arange(-400.,401.)
        for s,timed in sample_rows:
            if timed is None:
                xx,yy,_=path(np.array([s]));center=np.array([xx[0],yy[0]])
            else:center=np.array([timed.x_pix,timed.y_pix])
            px,py,_=path(np.array([max(0,s-.5),min(length,s+.5)]))
            tangent=np.array([px[1]-px[0],py[1]-py[0]]);tangent/=np.linalg.norm(tangent)
            normal=np.array([-tangent[1],tangent[0]])
            sky=pixel_to_skycoord([center[0]-.5*tangent[0],center[0]+.5*tangent[0]], [center[1]-.5*tangent[1],center[1]+.5*tangent[1]],wcs,origin=0,mode='all')
            scale=float(sky[0].separation(sky[1]).arcsec)
            speed=float(np.interp(s,ss,rates)) if ss.min()-1e-6<=s<=ss.max()+1e-6 else np.nan
            dwell=scale/(speed*3600) if np.isfinite(speed) and speed>0 else np.nan
            profile,saturated=extract(hdu,center,normal,offset,satlevel)
            signal,bg=subtract_background(offset,profile)
            for aperture in ([adaptive_halfwidth(width_table,s,event)] if adaptive else [10,24,30,60,100,150,200]):
                mask=abs(offset)<=aperture
                complete=bool(np.isfinite(signal[mask]).all())
                flux=float(np.sum(signal[mask])) if complete else np.nan
                sat=bool(saturated[mask].any())
                # Low fluxes are retained; never replace negative samples with a median.
                m=magnitude(flux,dwell,zp) if not sat else np.nan
                rows.append(dict(event=event,sample_kind='amos_frame' if timed is not None else 'along_trail',
                    frame=int(timed.frame) if timed is not None else np.nan,time_utc=timed.time_utc if timed is not None else '',
                    along_pix=s,x_pix=center[0],y_pix=center[1],aperture_halfwidth_pix=aperture,
                    aperture_kind=('plateau_plus_wings' if event=='0785' else 'six_sigma_observed_core') if adaptive else 'fixed',
                    longitudinal_sample_pix=1.,background_adu=bg,net_flux_adu=flux,
                    angular_speed_deg_s=speed,along_scale_arcsec_pix=scale,dwell_time_s=dwell,
                    exposure_s=exposure,magzpt_ab=zp,saturated=sat,
                    exposure_normalized_mag_ab=magnitude(flux,exposure,zp) if not sat else np.nan,
                    dwell_corrected_mag_ab=m,
                    clipped_flux_mag_ab=magnitude(flux,dwell,zp) if sat else np.nan,
                    correction_mag=2.5*np.log10(dwell/exposure) if np.isfinite(dwell) else np.nan,
                    status='saturated_no_recovered_magnitude' if sat else ('outside_timed_arc' if not np.isfinite(dwell) else ('nonpositive_or_incomplete_flux' if not np.isfinite(m) else 'conditional_aperture_magnitude'))))
    data=pd.DataFrame(rows)
    data.to_csv(out/f'{stem}_photometry.csv',index=False)
    data[data.sample_kind=='amos_frame'].to_csv(out/f'{stem}_photometry_at_amos.csv',index=False)
    (out/'metadata.json').write_text(json.dumps(dict(
        fits=meta['inputs']['fits'],zero_point_ab=zp,zero_point_comment=header.comments['MAGZPT'],
        exposure_s=exposure,saturation_adu=satlevel,step_pix=step,adaptive_aperture=adaptive,
        aperture_rule='Faint: ceil(6*observed_FWHM/2.35482). Bolide: ceil(max(observed_plateau80,observed_FWHM)/2 + max(12,6*stellar_FWHM/2.35482)). Widths median-filtered over seven valid samples then interpolated.',
        background='Robust linear fit to sidebands |offset|>320 pixels within +/-400-pixel strip',
        flux='Signed sum of interpolated background-subtracted transverse samples per one-pixel longitudinal slice',
        angular_speed='Unprojected XML-derived ICRS directions predicted at ATLAS; finite differences interpolated at frame times and along registered arc',
        calibration='Header MAGZPT count-rate convention, central value; spatial zero-point tilt not applied without independently verified normalization',
        limitations=['Conditional head-dominated AB aperture magnitudes, not AMOS visual magnitudes or absolute meteor magnitudes',
        'No speed/time extrapolation beyond first and last associated AMOS positions',
        'No clipping correction or recovered saturated magnitude; clipped_flux_mag_ab is diagnostic only',
        'Finite apertures exclude wings; background stars may contaminate individual samples',
        'No temporal separation of persistent emission; no PSF/aperture correction or calibrated total uncertainties',
        'Adjacent bilinear samples are correlated; no smoothing or imputation in exported measurements']),indent=2))
    fig,axes=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
    along=data[data.sample_kind=='along_trail']
    for aperture,g in along.groupby('aperture_kind' if adaptive else 'aperture_halfwidth_pix'):
        axes[0].plot(g.along_pix,g.net_flux_adu,lw=.7,label=str(aperture) if adaptive else f'+/-{aperture} px')
        axes[1].plot(g.along_pix,g.dwell_corrected_mag_ab,lw=.8)
    for ax in axes:ax.axvspan(ss.min(),ss.max(),color='grey',alpha=.1);ax.set_xlabel('Distance along measured trail (pixel)');ax.grid(alpha=.2)
    axes[0].set_ylabel('Background-subtracted ADU / slice');axes[0].legend(ncol=4,fontsize=8)
    axes[1].set_ylabel('ATLAS c-band magnitude');axes[1].invert_yaxis()
    fig.suptitle(f'{event}: conditional photometry; shaded = AMOS-associated arc\nSaturated magnitudes omitted; aperture colours match upper panel')
    fig.savefig(out/f'{stem}_photometry.png',dpi=160);plt.close(fig)
    print(event,'saved',len(data),'rows',flush=True)
    return data


def main():
    """Parse extraction settings and write per-event plus combined photometry products."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--step',type=float,default=5.);p.add_argument('--adaptive',action='store_true');p.add_argument('--events',nargs='+',default=['0983','0930','0785'],help='Event folder names under outputs/');args=p.parse_args()
    if args.step<=0:p.error('step must be positive')
    data=pd.concat([run(args.root,e,args.step,args.adaptive) for e in args.events],ignore_index=True)
    out=args.root/'reports'/('photometry_adaptive' if args.adaptive else 'photometry');out.mkdir(parents=True,exist_ok=True)
    data[data.sample_kind=='amos_frame'].to_csv(out/'photometry_at_amos.csv',index=False)
    (out/'README.md').write_text(
        '# ATLAS trail photometry\n\n'
        'Per-event products are under outputs/<event>/photometry[_adaptive]/. '
        'The combined photometry_at_amos.csv contains associated frame samples. '
        'Use local angular rates and the verified header count-rate zero point; '
        'native c-band values retain historical *_ab column names. '
        'No magnitude is recovered for saturated support or outside the timed arc. '
        'Formal extraction does not establish total calibration accuracy.\n')


if __name__=='__main__':main()
