#!/usr/bin/env python3
"""Extract ATLAS meteor astrometry automatically, with a legacy manual mode.

The default CLI delegates to automatic_trail.py: detect long Hough candidates
in a strided preview, fit full-resolution transverse Gaussian/top-hat profiles,
reject inconsistent ridge samples, transform the FITS WCS to ICRS and fit a
spherical great circle. Typical trails span thousands of detector pixels.
Optional endpoint extensions inspect signal without adding accepted astrometry.

The --manual branch retains interactive selection and older full-image width,
brightness and display diagnostics. Shared fitters estimate stellar Gaussian
PSFs and source top-hats convolved with Gaussian seeing. A top-hat fit width is
already pre-PSF and must not be Gaussian-deconvolved again. Threshold/percentile
widths and Gaussian FWHM describe different aspects of the profile.

Image coordinates are zero-based pixels, intensities ADU, sky angles degrees,
and PSF sigmas/FWHMs pixels. Legacy dwell photometry uses
m = ZP - 2.5 log10(F/t_dwell), t_dwell = L_ap/v_pix, with a supplied single speed
or an all-sky CSV estimate assuming the fixed ALLSKY_FRAME_DT cadence. For the
current frame-dependent, background-subtracted photometry and saturation veto,
use meteor_photometry.py instead. The automatic CLI exports astrometry, not
calibrated photometry. See docs/SCRIPTS.md for the processing order and --help for options.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""

import argparse
import csv
import json
import subprocess
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import median_filter, gaussian_filter1d, maximum_filter
from scipy.optimize import curve_fit
from scipy.special import erf
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from pathlib import Path

# ================= K O N F I G U R Á C I A =================
ZP_OVERRIDE = 25.0
AP_HALFWIDTH = 12.0
PROFILE_HALFWIDTH = 60.0   # widened from 40 to better capture broad meteor cross-sections

ALIGN_OFFSET_RANGE = 20.0
ALIGN_ANGLE_RANGE = 5.0

FLUX_MEDIAN_WINDOW = 15
SMOOTH_SIGMA = 2.0
VIS_RADIUS = 6
VIS_THICK = 2
DETECTION_SIGMA = 5.0
SNR_THRESH_FWHM = 2.0

# Gaussian-fit settings for cross-track profiles
GAUSS_INIT_FWHM = 2.7
GAUSS_MIN_SIGMA = 0.3
GAUSS_MAX_SIGMA = 12.0
GAUSS_MAX_CENTER_OFFSET = 8.0
GAUSS_MIN_SNR = 3.0
CORE_FIT_HALFWIDTH = 5.0
CORE_GAUSS_MAX_SIGMA = 4.0
SIGMA_BOX_MULTIPLIER = 6.0
THREED_ALONG_STEP = 4

# New width thresholds
WIDTH_SIGMA_LEVELS = (3.0, 5.0)

# Meteor motion / dwell-time settings
ALLSKY_FRAME_DT = 1.0 / 20.0
LONGITUDINAL_APERTURE_PIX = 1.0   # original method samples ~1 px slice along the trail


def robust_mad(data):
    """Return the unscaled NaN-ignoring MAD, with a 1e-6 floor for nonpositive MAD."""
    med = np.nanmedian(data)
    mad = np.nanmedian(np.abs(data - med))
    return mad if mad > 0 else 1e-6


def gauss1d(x, amp, mu, sigma, bg):
    """Evaluate a Gaussian amplitude plus constant background; x/mu/sigma are pixels."""
    return bg + amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def fit_gaussian_cross_track(profile):
    """
    Fit a 1D Gaussian to the cross-track profile.

    Returns:
      fwhm_gauss, mu, sigma, bg, amp, snr

    where mu is the center offset in pixels relative to the profile midpoint.
    """
    valid_idx = np.where(np.isfinite(profile))[0]
    if len(valid_idx) < 20:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    y = profile[valid_idx].astype(float)
    x = valid_idx.astype(float) - PROFILE_HALFWIDTH

    edge_n = min(10, len(y) // 3)
    if edge_n < 3:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    bg_pixels = np.concatenate((y[:edge_n], y[-edge_n:]))
    bg0 = np.nanmedian(bg_pixels)
    bg_std = robust_mad(bg_pixels)

    y_sub = y - bg0
    if not np.any(np.isfinite(y_sub)):
        return np.nan, np.nan, np.nan, bg0, np.nan, np.nan

    peak_idx = np.nanargmax(y_sub)
    amp0 = y_sub[peak_idx]
    mu0 = x[peak_idx]
    sigma0 = max(GAUSS_INIT_FWHM / 2.354820045, 0.8)

    if amp0 <= 0 or amp0 < GAUSS_MIN_SNR * bg_std:
        return np.nan, np.nan, np.nan, bg0, amp0, amp0 / max(bg_std, 1e-6)

    try:
        popt, _ = curve_fit(
            gauss1d,
            x,
            y,
            p0=[amp0, mu0, sigma0, bg0],
            bounds=([0.0, -GAUSS_MAX_CENTER_OFFSET, GAUSS_MIN_SIGMA, -np.inf],
                    [np.inf, GAUSS_MAX_CENTER_OFFSET, GAUSS_MAX_SIGMA, np.inf]),
            maxfev=10000,
        )
        amp, mu, sigma, bg = popt
    except Exception:
        return np.nan, np.nan, np.nan, bg0, amp0, amp0 / max(bg_std, 1e-6)

    if not np.isfinite(amp) or not np.isfinite(mu) or not np.isfinite(sigma):
        return np.nan, np.nan, np.nan, bg0, amp0, amp0 / max(bg_std, 1e-6)

    snr = amp / max(bg_std, 1e-6)
    if amp <= 0 or snr < GAUSS_MIN_SNR:
        return np.nan, np.nan, np.nan, bg, amp, snr

    fwhm = 2.354820045 * abs(sigma)
    return fwhm, mu, sigma, bg, amp, snr




def flat_top_gaussian_wings(x, amp, mu, halfwidth, sigma, bg):
    """Top-hat of intrinsic half-width ``halfwidth`` convolved with a Gaussian PSF.

    ``amp`` is the plateau amplitude in the well-resolved limit.  Unlike the old
    piecewise flat+wing approximation, ``2*halfwidth`` is now the intrinsic
    (pre-seeing / pre-PSF) trail width.
    """
    x = np.asarray(x, dtype=float)
    sigma = max(float(sigma), 1e-6)
    z1 = (x - mu + halfwidth) / (np.sqrt(2.0) * sigma)
    z2 = (x - mu - halfwidth) / (np.sqrt(2.0) * sigma)
    return bg + 0.5 * amp * (erf(z1) - erf(z2))


def fit_flat_top_cross_track(profile, max_halfwidth=55.0, psf_sigma=None):
    """Fit an intrinsic top-hat trail convolved with a Gaussian PSF.

    If ``psf_sigma`` is supplied (recommended), it is fixed to the stellar PSF
    measured from the same image.  The returned ``flat_width = 2*h`` is then an
    estimate of the intrinsic angular trail width and must NOT be deconvolved a
    second time.  If no stellar PSF is available, sigma is fitted freely and the
    width is less physically constrained.

    Returns: flat_width, mu, psf_sigma_used, bg, amp, snr, rms
    """
    valid_idx = np.where(np.isfinite(profile))[0]
    if len(valid_idx) < 20:
        return (np.nan,) * 7
    y = profile[valid_idx].astype(float)
    x = valid_idx.astype(float) - PROFILE_HALFWIDTH
    edge_n = min(10, len(y) // 3)
    if edge_n < 3:
        return (np.nan,) * 7
    bg_pixels = np.concatenate((y[:edge_n], y[-edge_n:]))
    bg0 = np.nanmedian(bg_pixels)
    bg_std = robust_mad(bg_pixels)
    ys = y - bg0
    amp0 = float(np.nanmax(ys)) if np.any(np.isfinite(ys)) else np.nan
    if not np.isfinite(amp0) or amp0 <= 0 or amp0 < GAUSS_MIN_SNR * bg_std:
        return np.nan, np.nan, np.nan, bg0, amp0, amp0/max(bg_std,1e-6), np.nan

    hi = ys >= 0.85 * amp0
    ids = np.where(hi)[0]
    if len(ids) >= 2:
        pk = int(np.nanargmax(ys))
        groups = np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)
        grp = next((g for g in groups if pk in g), max(groups, key=len))
        left0, right0 = x[grp[0]], x[grp[-1]]
        mu0 = 0.5 * (left0 + right0)
        h0 = max(0.5, 0.5 * (right0 - left0))
    else:
        mu0 = float(x[np.nanargmax(ys)])
        h0 = 1.0
    h0 = min(h0, max_halfwidth * 0.9)

    try:
        if psf_sigma is not None and np.isfinite(psf_sigma) and psf_sigma > 0:
            sig_fixed = float(psf_sigma)
            def model_fixed(xx, amp, mu, halfwidth, bg):
                """Evaluate a top-hat convolved with the fixed stellar Gaussian sigma."""
                return flat_top_gaussian_wings(xx, amp, mu, halfwidth, sig_fixed, bg)
            popt, _ = curve_fit(
                model_fixed, x, y, p0=[amp0, mu0, h0, bg0],
                bounds=([0.0, -GAUSS_MAX_CENTER_OFFSET, 0.0, -np.inf],
                        [np.inf, GAUSS_MAX_CENTER_OFFSET, max_halfwidth, np.inf]),
                maxfev=30000)
            amp, mu, halfwidth, bg = popt
            sigma = sig_fixed
        else:
            sigma0 = 3.0
            popt, _ = curve_fit(
                flat_top_gaussian_wings, x, y, p0=[amp0, mu0, h0, sigma0, bg0],
                bounds=([0.0, -GAUSS_MAX_CENTER_OFFSET, 0.0, GAUSS_MIN_SIGMA, -np.inf],
                        [np.inf, GAUSS_MAX_CENTER_OFFSET, max_halfwidth, 30.0, np.inf]),
                maxfev=30000)
            amp, mu, halfwidth, sigma, bg = popt
    except Exception:
        return np.nan, np.nan, np.nan, bg0, amp0, amp0/max(bg_std,1e-6), np.nan

    snr = amp / max(bg_std, 1e-6)
    if amp <= 0 or snr < GAUSS_MIN_SNR:
        return np.nan, np.nan, np.nan, bg, amp, snr, np.nan
    model = flat_top_gaussian_wings(x, amp, mu, halfwidth, sigma, bg)
    rms = float(np.sqrt(np.nanmean((y-model)**2)))
    return 2.0*abs(halfwidth), mu, abs(sigma), bg, amp, snr, rms


def estimate_stellar_fwhm(data, pt1, pt2, max_stars=80):
    """Estimate the stellar PSF FWHM perpendicular to the meteor trail.

    Candidate stars are fit with a 2-D elliptical Gaussian plus constant
    background.  The fitted covariance is projected onto the cross-trail
    direction, so the returned FWHM is directly appropriate for Gaussian
    deconvolution and for the PSF used by the flat-top convolution model.
    """
    from scipy.optimize import least_squares

    arr = np.asarray(data, dtype=float)
    h, w = arr.shape
    med = np.nanmedian(arr)
    noise = robust_mad(arr)
    if not np.isfinite(noise) or noise <= 0:
        return np.nan, 0

    p1 = np.array(pt1, float); p2 = np.array(pt2, float)
    trail = p2 - p1
    vn = np.hypot(trail[0], trail[1])
    if vn <= 0:
        return np.nan, 0
    # Image coordinates are (x,y); unit normal to the meteor trail.
    nx, ny = -trail[1] / vn, trail[0] / vn

    mx = maximum_filter(np.nan_to_num(arr, nan=med), size=7, mode='nearest')
    cand = np.argwhere((arr == mx) & (arr > med + 12.0 * noise))
    if len(cand) == 0:
        return np.nan, 0

    finite = arr[np.isfinite(arr)]
    peak_cap = np.nanpercentile(finite, 99.98)
    vals = []
    half = 7                       # 15x15 fitting box
    Y, X = np.mgrid[-half:half+1, -half:half+1]

    def model(par):
        """Evaluate the local stellar elliptical-Gaussian intensity model in ADU."""
        amp, x0, y0, sx, sy, theta, bg = par
        ct, st = np.cos(theta), np.sin(theta)
        xp = ct*(X-x0) + st*(Y-y0)
        yp = -st*(X-x0) + ct*(Y-y0)
        return bg + amp*np.exp(-0.5*((xp/sx)**2 + (yp/sy)**2))

    for yy, xx in cand:
        if xx < half+1 or yy < half+1 or xx >= w-half-1 or yy >= h-half-1:
            continue
        # Exclude stars close to the meteor trail.
        if abs(trail[0]*(p1[1]-yy) - (p1[0]-xx)*trail[1]) / vn < 80:
            continue
        patch = arr[yy-half:yy+half+1, xx-half:xx+half+1]
        if not np.all(np.isfinite(patch)) or np.nanmax(patch) >= peak_cap:
            continue
        edge = np.r_[patch[0,:], patch[-1,:], patch[1:-1,0], patch[1:-1,-1]]
        bg0 = float(np.nanmedian(edge))
        amp0 = float(np.nanmax(patch) - bg0)
        if amp0 < 12.0*noise:
            continue
        p0 = np.array([amp0, 0.0, 0.0, 1.5, 1.5, 0.0, bg0])
        lo = [0.0, -2.5, -2.5, 0.5, 0.5, -np.pi/2, bg0-5*noise]
        hi = [np.inf, 2.5, 2.5, 5.0, 5.0, np.pi/2, bg0+5*noise]
        try:
            fit = least_squares(lambda par: (model(par)-patch).ravel(), p0,
                                bounds=(lo,hi), loss='soft_l1', f_scale=max(noise,1e-6),
                                max_nfev=400)
        except Exception:
            continue
        if not fit.success:
            continue
        amp, x0, y0, sx, sy, theta, bg = fit.x
        if abs(x0) > 2.0 or abs(y0) > 2.0:
            continue
        if max(sx,sy)/min(sx,sy) > 2.0:
            continue
        resid = patch-model(fit.x)
        if robust_mad(resid) > 3.0*noise:
            continue
        # Covariance in image x,y coordinates.
        ct, st = np.cos(theta), np.sin(theta)
        R = np.array([[ct, -st],[st, ct]])
        C = R @ np.diag([sx*sx, sy*sy]) @ R.T
        sig_perp2 = nx*(C[0,0]*nx + C[0,1]*ny) + ny*(C[1,0]*nx + C[1,1]*ny)
        if sig_perp2 <= 0:
            continue
        fwhm = 2.354820045*np.sqrt(sig_perp2)
        if 1.0 <= fwhm <= 8.0:
            vals.append(float(fwhm))
        if len(vals) >= max_stars:
            break

    if len(vals) < 5:
        return np.nan, len(vals)
    vals = np.asarray(vals)
    m = np.nanmedian(vals); mad = robust_mad(vals)
    good = vals[np.abs(vals-m) <= max(0.25, 3.0*mad)]
    return float(np.nanmedian(good)), int(len(good))

def fit_core_gaussian_cross_track(profile, core_halfwidth=CORE_FIT_HALFWIDTH):
    """
    Fit a Gaussian only to the profile core, restricted to +/- core_halfwidth
    around the brightest cross-track peak. This is intended to track the
    PSF-like meteor core. W10_90 is retained only as an extended-width diagnostic for flat-top mode.

    Returns:
      fwhm_gauss, mu, sigma, bg, amp, snr
    where mu is in pixels relative to the profile midpoint.
    """
    valid_idx = np.where(np.isfinite(profile))[0]
    if len(valid_idx) < 20:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    y_full = profile[valid_idx].astype(float)
    x_full = valid_idx.astype(float) - PROFILE_HALFWIDTH

    edge_n = min(10, len(y_full) // 3)
    if edge_n < 3:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    bg_pixels = np.concatenate((y_full[:edge_n], y_full[-edge_n:]))
    bg0 = np.nanmedian(bg_pixels)
    bg_std = robust_mad(bg_pixels)

    y_sub = y_full - bg0
    if not np.any(np.isfinite(y_sub)):
        return np.nan, np.nan, np.nan, bg0, np.nan, np.nan

    peak_idx = np.nanargmax(y_sub)
    amp0 = y_sub[peak_idx]
    mu0 = x_full[peak_idx]
    sigma0 = max(GAUSS_INIT_FWHM / 2.354820045, 0.8)

    if amp0 <= 0 or amp0 < GAUSS_MIN_SNR * bg_std:
        return np.nan, np.nan, np.nan, bg0, amp0, amp0 / max(bg_std, 1e-6)

    core_mask = np.abs(x_full - mu0) <= core_halfwidth
    if np.sum(core_mask) < 7:
        return np.nan, np.nan, np.nan, bg0, amp0, amp0 / max(bg_std, 1e-6)

    x = x_full[core_mask]
    y = y_full[core_mask]

    try:
        popt, _ = curve_fit(
            gauss1d,
            x,
            y,
            p0=[amp0, mu0, sigma0, bg0],
            bounds=([0.0, mu0 - 2.0, GAUSS_MIN_SIGMA, -np.inf],
                    [np.inf, mu0 + 2.0, CORE_GAUSS_MAX_SIGMA, np.inf]),
            maxfev=10000,
        )
        amp, mu, sigma, bg = popt
    except Exception:
        return np.nan, np.nan, np.nan, bg0, amp0, amp0 / max(bg_std, 1e-6)

    if not np.isfinite(amp) or not np.isfinite(mu) or not np.isfinite(sigma):
        return np.nan, np.nan, np.nan, bg0, amp0, amp0 / max(bg_std, 1e-6)

    snr = amp / max(bg_std, 1e-6)
    if amp <= 0 or snr < GAUSS_MIN_SNR:
        return np.nan, np.nan, np.nan, bg, amp, snr

    fwhm = 2.354820045 * abs(sigma)
    return fwhm, mu, sigma, bg, amp, snr

def calc_fwhm_1d(profile):
    """
    Original half-maximum width estimator.
    Returns:
      fwhm, bg, bg_std, peak_sub
    """
    valid_idx = np.where(np.isfinite(profile))[0]
    if len(valid_idx) < 20:
        return np.nan, np.nan, np.nan, np.nan

    bg_pixels = np.concatenate((profile[valid_idx[:10]], profile[valid_idx[-10:]]))
    bg = np.nanmedian(bg_pixels)
    bg_std = robust_mad(bg_pixels)

    prof_sub = profile - bg
    if not np.any(np.isfinite(prof_sub)):
        return np.nan, bg, bg_std, np.nan

    peak_idx = np.nanargmax(prof_sub)
    peak_val = prof_sub[peak_idx]

    if peak_val < SNR_THRESH_FWHM * bg_std or peak_val <= 0:
        return np.nan, bg, bg_std, peak_val

    hm = peak_val / 2.0

    left_idx = peak_idx
    while left_idx > 0 and prof_sub[left_idx] >= hm:
        left_idx -= 1

    right_idx = peak_idx
    while right_idx < len(prof_sub) - 1 and prof_sub[right_idx] >= hm:
        right_idx += 1

    if left_idx < peak_idx:
        y1, y2 = prof_sub[left_idx], prof_sub[left_idx + 1]
        left_cross = left_idx + (hm - y1) / (y2 - y1 + 1e-6)
    else:
        left_cross = left_idx

    if right_idx > peak_idx:
        y1, y2 = prof_sub[right_idx - 1], prof_sub[right_idx]
        right_cross = (right_idx - 1) + (hm - y1) / (y2 - y1 + 1e-6)
    else:
        right_cross = right_idx

    fwhm = right_cross - left_cross

    if fwhm > PROFILE_HALFWIDTH * 1.8:
        return np.nan, bg, bg_std, peak_val

    return (fwhm if fwhm > 0 else np.nan), bg, bg_std, peak_val


def calc_threshold_width(profile, nsigma):
    """
    Full width above background + nsigma * sigma_bg.
    Uses the same edge pixels for background estimate as the original code.
    """
    valid_idx = np.where(np.isfinite(profile))[0]
    if len(valid_idx) < 20:
        return np.nan

    bg_pixels = np.concatenate((profile[valid_idx[:10]], profile[valid_idx[-10:]]))
    bg = np.nanmedian(bg_pixels)
    bg_std = robust_mad(bg_pixels)
    threshold = bg + nsigma * bg_std

    prof = profile.copy()
    mask = np.isfinite(prof) & (prof > threshold)
    idx = np.where(mask)[0]
    if len(idx) < 2:
        return np.nan

    left = idx[0]
    right = idx[-1]

    # linear interpolation at threshold crossings
    if left > 0 and np.isfinite(prof[left - 1]) and np.isfinite(prof[left]):
        y1, y2 = prof[left - 1], prof[left]
        left_cross = (left - 1) + (threshold - y1) / (y2 - y1 + 1e-6)
    else:
        left_cross = left

    if right < len(prof) - 1 and np.isfinite(prof[right]) and np.isfinite(prof[right + 1]):
        y1, y2 = prof[right], prof[right + 1]
        right_cross = right + (threshold - y1) / (y2 - y1 + 1e-6)
    else:
        right_cross = right

    width = right_cross - left_cross
    return width if width > 0 else np.nan


def calc_flux_percentile_width(profile, low_q=0.10, high_q=0.90):
    """
    Width between low_q and high_q cumulative background-subtracted flux.
    More representative for broad trails than FWHM.
    """
    valid_idx = np.where(np.isfinite(profile))[0]
    if len(valid_idx) < 20:
        return np.nan

    bg_pixels = np.concatenate((profile[valid_idx[:10]], profile[valid_idx[-10:]]))
    bg = np.nanmedian(bg_pixels)

    prof_sub = profile - bg
    prof_sub[~np.isfinite(prof_sub)] = 0.0
    prof_sub[prof_sub < 0] = 0.0

    total = np.sum(prof_sub)
    if total <= 0:
        return np.nan

    csum = np.cumsum(prof_sub) / total
    x = np.arange(len(profile), dtype=float)

    x_low = np.interp(low_q, csum, x)
    x_high = np.interp(high_q, csum, x)
    width = x_high - x_low
    return width if width > 0 else np.nan


def read_allsky_motion_deg_per_sec(csv_path):
    """Return median small-angle rate in deg/s and arcsec/s from valid CSV rows.

    Rows require finite ra, dec and mag. Segment lengths use wrapped RA*cos(Dec)
    and the fixed ALLSKY_FRAME_DT, not per-row timestamps; missing rows can span
    more than one real interval. This legacy estimate is not the current
    XML-timestamp-based rate used in meteor_photometry.py.
    """
    ras = []
    decs = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mag_str = str(row["mag"]).strip().lower()
            if mag_str == "nan" or mag_str == "":
                continue

            try:
                ra = float(row["ra"])
                dec = float(row["dec"])
                mag = float(row["mag"])
            except Exception:
                continue

            if not (np.isfinite(ra) and np.isfinite(dec) and np.isfinite(mag)):
                continue

            ras.append(ra)
            decs.append(dec)

    ras = np.asarray(ras, dtype=float)
    decs = np.asarray(decs, dtype=float)

    if len(ras) < 2:
        raise RuntimeError("Not enough valid all-sky points with finite mag in CSV.")

    dra = np.diff(ras)
    dra = (dra + 180.0) % 360.0 - 180.0
    ddec = np.diff(decs)
    dec_mid = 0.5 * (decs[:-1] + decs[1:])

    seg_deg = np.sqrt((dra * np.cos(np.radians(dec_mid))) ** 2 + ddec ** 2)
    seg_deg = seg_deg[np.isfinite(seg_deg) & (seg_deg > 0)]

    if len(seg_deg) == 0:
        raise RuntimeError("Could not derive valid angular-motion segments from CSV.")

    motion_deg_s = np.median(seg_deg / ALLSKY_FRAME_DT)
    motion_arcsec_s = motion_deg_s * 3600.0
    return motion_deg_s, motion_arcsec_s


def get_pixel_scale_arcsec_per_pix(header):
    """Read a representative arcsec/pixel scale from header keys or celestial WCS.

    CDELT values are converted from degrees/pixel. A scalar header/median WCS
    scale omits local distortion variation; current precision reductions use
    local direction-dependent WCS separations instead.
    """
    for key in ("PIXSCALE", "PIXSCAL1", "SECPIX", "CDELT1", "CDELT2"):
        if key in header:
            val = float(header[key])
            if key.startswith("CDELT"):
                return abs(val) * 3600.0
            if np.isfinite(val) and val > 0:
                return abs(val)

    try:
        wcs = WCS(header)
        scales_deg = proj_plane_pixel_scales(wcs)
        scales_arcsec = np.abs(scales_deg) * 3600.0
        scales_arcsec = scales_arcsec[np.isfinite(scales_arcsec) & (scales_arcsec > 0)]
        if len(scales_arcsec) > 0:
            return float(np.median(scales_arcsec))
    except Exception:
        pass

    raise RuntimeError("Could not determine pixel scale from FITS header/WCS.")


def select_points_interactively(fits_path):
    """Show the FITS image and return clicked zero-based detector points for manual mode."""
    print(f"--- Otváram {fits_path} pre manuálny výber bodov ---")
    with fits.open(fits_path) as hdul:
        data = hdul[0].data.astype(float)

    med = np.nanmedian(data)
    mad = robust_mad(data)
    vmin = med - 2 * mad
    vmax = med + 15 * mad

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_title("1. ZAPNI Lupu (dole vľavo) a zazoomuj si na meteor.\n"
                 "2. VYPNI Lupu.\n"
                 "3. Klikni ĽAVÝM tlačidlom 2 body. (PRAVÝM tlačidlom bod zrušíš).",
                 fontsize=12, fontweight='bold')

    ax.imshow(data, cmap='gray', origin='upper', vmin=vmin, vmax=vmax)
    points = []

    def onclick(event):
        """Record two left-click positions or undo the last with a right click; ignore toolbar use."""
        toolbar = getattr(fig.canvas.manager, "toolbar", None)
        mode = getattr(toolbar, "mode", "") if toolbar is not None else ""

        if mode != "":
            return
        if event.inaxes != ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        if event.button == 1:
            points.append((event.xdata, event.ydata))
            ax.plot(event.xdata, event.ydata, 'yo', markersize=8, markeredgecolor='red')
            fig.canvas.draw()
            print(f"Zaznamenaný bod {len(points)}: (x={event.xdata:.1f}, y={event.ydata:.1f})")

            if len(points) == 2:
                print("Oba body boli vybrané. Zatváram okno a pokračujem vo výpočte...")
                plt.close(fig)

        elif event.button == 3 and len(points) > 0:
            points.pop()
            print("Posledný bod bol zrušený.")
            ax.cla()
            ax.set_title("1. ZAPNI Lupu (dole vľavo) a zazoomuj si na meteor.\n"
                         "2. VYPNI Lupu.\n"
                         "3. Klikni ĽAVÝM tlačidlom 2 body. (PRAVÝM tlačidlom bod zrušíš).",
                         fontsize=12, fontweight='bold')
            ax.imshow(data, cmap='gray', origin='upper', vmin=vmin, vmax=vmax)
            for p in points:
                ax.plot(p[0], p[1], 'yo', markersize=8, markeredgecolor='red')
            fig.canvas.draw()

    fig.canvas.mpl_connect('button_press_event', onclick)
    print("Prebieha interaktívny režim. Riaď sa pokynmi v okne s obrázkom...")
    plt.show()

    if len(points) < 2:
        raise ValueError("Neboli vybrané 2 body. Skript bol prerušený.")

    return points[0], points[1]



def fit_line_tls(points_xy):
    """Fit a straight line to 2D points with total least squares / PCA."""
    pts = np.asarray(points_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 2:
        return None

    center = np.nanmean(pts, axis=0)
    arr = pts - center
    if not np.all(np.isfinite(arr)):
        return None

    try:
        _, _, vh = np.linalg.svd(arr, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    direction = vh[0]
    norm = np.hypot(direction[0], direction[1])
    if not np.isfinite(norm) or norm == 0:
        return None
    direction = direction / norm
    return center, direction


def line_segment_from_points(points_xy, center, direction):
    """Return endpoints of the TLS-fit segment spanning the projected point cloud."""
    pts = np.asarray(points_xy, dtype=float)
    proj = (pts - center) @ direction
    tmin = float(np.nanmin(proj))
    tmax = float(np.nanmax(proj))
    p1 = center + tmin * direction
    p2 = center + tmax * direction
    return p1, p2, tmin, tmax


def write_interactive_3d_html(X, Y, Z, base):
    """Try to save an interactive Plotly HTML surface. Returns path or None."""
    out_html = base + "_diff_3d_surface_interactive.html"
    try:
        import plotly.graph_objects as go

        surf = go.Surface(x=X, y=Y, z=Z, colorscale='Viridis', showscale=True, colorbar=dict(title='Intensity - background [ADU]'))
        fig = go.Figure(data=[surf])
        fig.update_layout(
            title=f'3D tvar meteoru (+/- {SIGMA_BOX_MULTIPLIER:.0f}σ max box) - {base}',
            scene=dict(
                xaxis_title='X [pixel]',
                yaxis_title='Y [pixel]',
                zaxis_title='Intensity - background [ADU]',
                aspectmode='data',
            ),
            margin=dict(l=0, r=0, t=50, b=0),
        )
        fig.write_html(out_html, include_plotlyjs='cdn')
        return out_html
    except Exception:
        return None


def smooth_valid_only(arr, sigma=SMOOTH_SIGMA):
    """Smooth only contiguous valid regions; keep NaNs outside valid data."""
    arr = np.asarray(arr, dtype=float)
    out = np.full_like(arr, np.nan)
    valid = np.isfinite(arr)
    if np.sum(valid) < 3:
        return out

    idx = np.where(valid)[0]
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(idx) - 1]

    for s, e in zip(starts, ends):
        seg_idx = idx[s:e+1]
        vals = arr[seg_idx]
        out[seg_idx] = gaussian_filter1d(vals, sigma=sigma) if len(vals) >= 3 else vals
    return out


def plot_cross_section_samples(data, w, h, x0, y0, vx, vy, px, py, t_meteor, segment_mask,
                               raw_gauss_fwhm, raw_gauss_mu, raw_gauss_sigma,
                               raw_core_fwhm, raw_core_mu, raw_core_sigma, base,
                               n_samples=8, profile_model="gaussian", flat_max_halfwidth=55.0, stellar_fwhm_pix=None):
    """Plot selected cross-track profiles with wide/full and core-only Gaussian fits."""
    out_profiles = base + "_diff_cross_sections.png"
    seg_idx = np.where(segment_mask)[0]
    if len(seg_idx) < 3:
        return None

    sample_idx = np.linspace(seg_idx[0], seg_idx[-1], min(n_samples, len(seg_idx)), dtype=int)
    sample_idx = np.unique(sample_idx)
    if len(sample_idx) == 0:
        return None

    fig, axes = plt.subplots(len(sample_idx), 2, figsize=(12, 3.2 * len(sample_idx)), squeeze=False)
    xs = np.arange(-PROFILE_HALFWIDTH, PROFILE_HALFWIDTH + 1, 1.0, dtype=float)

    for row, i in enumerate(sample_idx):
        t = t_meteor[i]
        cx_ex, cy_ex = x0 + vx * t, y0 + vy * t
        profile = []
        for u in xs:
            ix = int(round(cx_ex + px * u))
            iy = int(round(cy_ex + py * u))
            if 0 <= ix < w and 0 <= iy < h:
                profile.append(data[iy, ix])
            else:
                profile.append(np.nan)
        profile = np.array(profile, dtype=float)

        fwhm_full, mu_full, sigma_full, bg_full, amp_full, snr_full = fit_gaussian_cross_track(profile)
        fwhm_core, mu_core, sigma_core, bg_core, amp_core, snr_core = fit_core_gaussian_cross_track(profile)
        flat_width, flat_mu, flat_sigma, flat_bg, flat_amp, flat_snr, flat_rms = fit_flat_top_cross_track(profile, max_halfwidth=flat_max_halfwidth, psf_sigma=(stellar_fwhm_pix/2.354820045 if stellar_fwhm_pix is not None and np.isfinite(stellar_fwhm_pix) else None))

        if np.isfinite(raw_gauss_fwhm[i]):
            fwhm_full = raw_gauss_fwhm[i]
        if np.isfinite(raw_gauss_mu[i]):
            mu_full = raw_gauss_mu[i]
        if np.isfinite(raw_gauss_sigma[i]):
            sigma_full = raw_gauss_sigma[i]

        if np.isfinite(raw_core_fwhm[i]):
            fwhm_core = raw_core_fwhm[i]
        if np.isfinite(raw_core_mu[i]):
            mu_core = raw_core_mu[i]
        if np.isfinite(raw_core_sigma[i]):
            sigma_core = raw_core_sigma[i]

        ax1, ax2 = axes[row]
        valid = np.isfinite(profile)
        ax1.plot(xs[valid], profile[valid], color='black', linewidth=1.3, label='Profil')

        title_parts = [f'i={i}']
        model_for_resid = None

        # Keep the diagnostic model-specific.  In flat-top mode the Gaussian
        # fits are often meaningless (especially for clipped/saturated tops)
        # and only clutter the cross-section plot.  Conversely, in Gaussian
        # mode do not draw the flat-top fit.
        if profile_model == "gaussian":
            if np.isfinite(fwhm_core) and np.isfinite(mu_core) and np.isfinite(sigma_core) and np.isfinite(bg_core) and np.isfinite(amp_core):
                model_core = gauss1d(xs, amp_core, mu_core, sigma_core, bg_core)
                core_mask = np.abs(xs - mu_core) <= CORE_FIT_HALFWIDTH
                ax1.plot(xs[core_mask], model_core[core_mask], color='deepskyblue', linewidth=2.0, label='Core Gaussian')
                ax1.axvline(mu_core, color='blue', linestyle='--', linewidth=1.0, alpha=0.8)
                ax1.axvspan(mu_core - CORE_FIT_HALFWIDTH, mu_core + CORE_FIT_HALFWIDTH, color='lightskyblue', alpha=0.12)
                title_parts.append(f'core={fwhm_core:.2f}px')
                model_for_resid = model_core

        elif profile_model == "flat-top":
            if np.isfinite(flat_width) and np.isfinite(flat_mu) and np.isfinite(flat_sigma) and np.isfinite(flat_bg) and np.isfinite(flat_amp):
                model_flat = flat_top_gaussian_wings(xs, flat_amp, flat_mu, 0.5*flat_width, flat_sigma, flat_bg)
                ax1.plot(xs, model_flat, color='darkorange', linewidth=2.0, label='Top-hat * stellar PSF')
                ax1.axvline(flat_mu, color='darkorange', linestyle='--', linewidth=1.2)
                ax1.axvline(flat_mu - 0.5*flat_width, color='goldenrod', linestyle=':', linewidth=1.0)
                ax1.axvline(flat_mu + 0.5*flat_width, color='goldenrod', linestyle=':', linewidth=1.0)
                ax1.axvspan(flat_mu - 0.5*flat_width, flat_mu + 0.5*flat_width, color='gold', alpha=0.10)
                title_parts.append(f'flat={flat_width:.2f}px')
                title_parts.append(f'center={flat_mu:.2f}px')
                model_for_resid = model_flat
        if model_for_resid is not None:
            resid = profile - model_for_resid
            rvalid = np.isfinite(resid)
            ax2.plot(xs[rvalid], resid[rvalid], color='purple', linewidth=1.1)
            ax2.axhline(0.0, color='gray', linestyle='--', linewidth=1.0)
        else:
            ax2.axhline(0.0, color='gray', linestyle='--', linewidth=1.0)

        ax1.set_title(', '.join(title_parts), fontsize=10)
        # Gaussian-core diagnostics are intentionally zoomed in.  Flat-top
        # profiles can be tens of pixels wide, so expand the view enough to
        # show both fitted top-hat edges and the PSF wings instead of clipping
        # them at +/-12 px.
        xhalf = 12.0
        if profile_model == "flat-top" and np.isfinite(flat_width) and np.isfinite(flat_mu):
            psf_sig = (stellar_fwhm_pix / 2.354820045
                       if stellar_fwhm_pix is not None and np.isfinite(stellar_fwhm_pix)
                       else (flat_sigma if np.isfinite(flat_sigma) else 0.0))
            xhalf = max(xhalf, abs(flat_mu) + 0.5 * flat_width + 3.0 * psf_sig + 2.0)
            xhalf = min(float(PROFILE_HALFWIDTH), xhalf)
        ax1.set_xlim(-xhalf, xhalf)
        ax2.set_xlim(-xhalf, xhalf)
        ax1.set_xlabel('Priečny offset [pixel]')
        ax1.set_ylabel('ADU')
        ax2.set_xlabel('Priečny offset [pixel]')
        ax2.set_ylabel('Reziduum [ADU]')
        ax1.grid(True, alpha=0.3)
        ax2.grid(True, alpha=0.3)
        if row == 0:
            ax1.legend(fontsize=8, loc='upper right')

    fig.suptitle(f'Ukážky priečnych profilov meteoru - {base}', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(out_profiles, dpi=220)
    plt.close(fig)
    return out_profiles


def make_3d_meteor_surface(data, w, h, centerline_points_xy, normal_vec, sigma_box_halfwidth, base):
    """
    Build both a static PNG and, when Plotly is available, an interactive HTML
    3D surface of the meteor ribbon in actual image X/Y coordinates.
    """
    out_3d_png = base + "_diff_3d_surface.png"
    out_3d_html = None

    pts = np.asarray(centerline_points_xy, dtype=float)
    if pts.ndim != 2 or len(pts) < 3:
        return None, None

    px, py = float(normal_vec[0]), float(normal_vec[1])
    halfwidth = int(np.ceil(sigma_box_halfwidth))
    if halfwidth < 3:
        halfwidth = 3

    u_vals = np.arange(-halfwidth, halfwidth + 1, 1.0)
    X = np.full((len(pts), len(u_vals)), np.nan, dtype=float)
    Y = np.full_like(X, np.nan)
    Z = np.full_like(X, np.nan)

    global_bg = np.nanmedian(data)

    for ii, (cx_ref, cy_ref) in enumerate(pts):
        for jj, u in enumerate(u_vals):
            xx = cx_ref + u * px
            yy = cy_ref + u * py
            ix = int(round(xx))
            iy = int(round(yy))
            if 0 <= ix < w and 0 <= iy < h:
                X[ii, jj] = xx
                Y[ii, jj] = yy
                Z[ii, jj] = data[iy, ix] - global_bg

    if not np.any(np.isfinite(Z)):
        return None, None

    z_valid = Z[np.isfinite(Z)]
    z_lo = np.nanpercentile(z_valid, 5)
    z_hi = np.nanpercentile(z_valid, 99.5)
    Z = np.clip(Z, z_lo, z_hi)

    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(
        X, Y, Z, cmap='viridis', linewidth=0, antialiased=True,
        rcount=min(250, X.shape[0]), ccount=X.shape[1]
    )
    ax.set_xlabel('X [pixel]')
    ax.set_ylabel('Y [pixel]')
    ax.set_zlabel('Intensity - background [ADU]')
    ax.set_title(f'3D tvar meteoru (+/- {SIGMA_BOX_MULTIPLIER:.0f}σ max box) - {base}')
    fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.08, label='Intensity - background [ADU]')
    ax.view_init(elev=28, azim=-62)
    plt.tight_layout()
    plt.savefig(out_3d_png, dpi=220)
    plt.close(fig)

    out_3d_html = write_interactive_3d_html(X, Y, Z, base)
    return out_3d_png, out_3d_html


def run_meteor_pipeline(fits_path, pt1, pt2, allsky_csv=None, meteor_speed_deg_s=None,
                        stellar_fwhm_pix=None, profile_model="gaussian", flat_max_halfwidth=55.0):
    """Run the legacy full-image manual astrometry/width/photometry reduction.

    pt1/pt2 are detector endpoints; profile widths and stellar_fwhm_pix are
    pixels. meteor_speed_deg_s supplies one fixed angular rate, or allsky_csv
    gives a legacy fixed-cadence estimate. Writes diagnostics to the working
    directory. Unlike the default automatic path, this branch copies the whole
    image and retains older calibration/selection assumptions; use the separate
    photometry/width scripts for the current event measurements.
    """
    print(f"\n--- Spúšťam analýzu ---")

    with fits.open(fits_path) as hdul:
        data = hdul[0].data.astype(float)
        header = hdul[0].header

    ZP = float(header.get("ZP", header.get("MAGZPT", ZP_OVERRIDE)))
    EXPTIME = float(header.get("EXPTIME", 1.0))

    global_med = np.nanmedian(data)
    global_mad = robust_mad(data)
    thresh_val = global_med + DETECTION_SIGMA * global_mad

    x1, y1 = float(pt1[0]), float(pt1[1])
    x2, y2 = float(pt2[0]), float(pt2[1])

    # ----- stellar PSF for physical flat-top width -----
    stellar_fwhm_source = "user"
    stellar_psf_nstars = None
    if stellar_fwhm_pix is None:
        stellar_fwhm_pix, stellar_psf_nstars = estimate_stellar_fwhm(data, (x1,y1), (x2,y2))
        if np.isfinite(stellar_fwhm_pix):
            stellar_fwhm_source = "automatic_same_fits"
            print(f"Automaticky stellar PSF: FWHM={stellar_fwhm_pix:.3f} px ({stellar_psf_nstars} stars)")
        else:
            stellar_fwhm_pix = None
            stellar_fwhm_source = "unavailable_free_sigma_fit"
            print("WARNING: stellar PSF sa nepodarilo spolahlivo zmerat; flat-top PSF sigma bude fitovana volne.")
    else:
        print(f"Pouzity zadany stellar PSF: FWHM={stellar_fwhm_pix:.3f} px")

    # ----- motion / dwell-time correction -----
    motion_deg_s = None
    motion_arcsec_s = None
    motion_pix_s = None
    dwell_time = None
    mag_brightening = 0.0
    pixscale_arcsec_pix = None

    if meteor_speed_deg_s is not None or allsky_csv is not None:
        pixscale_arcsec_pix = get_pixel_scale_arcsec_per_pix(header)

        if meteor_speed_deg_s is not None:
            motion_deg_s = float(meteor_speed_deg_s)
            if not np.isfinite(motion_deg_s) or motion_deg_s <= 0:
                raise RuntimeError("meteor_speed_deg_s must be a positive finite number.")
            motion_arcsec_s = motion_deg_s * 3600.0
            print("\n=== Meteor motion from user-supplied speed ===")
        else:
            motion_deg_s, motion_arcsec_s = read_allsky_motion_deg_per_sec(allsky_csv)
            print("\n=== Meteor motion from all-sky RA/Dec points ===")

        motion_pix_s = motion_arcsec_s / pixscale_arcsec_pix
        if not np.isfinite(motion_pix_s) or motion_pix_s <= 0:
            raise RuntimeError("Invalid motion_pix_s derived from meteor motion and FITS pixel scale.")

        dwell_time = LONGITUDINAL_APERTURE_PIX / motion_pix_s
        if not np.isfinite(dwell_time) or dwell_time <= 0:
            raise RuntimeError("Computed non-positive dwell time.")

        mag_brightening = 2.5 * np.log10(EXPTIME / dwell_time)

        print(f"ZP used: {ZP}")
        print(f"EXPTIME: {EXPTIME}")
        print(f"Meteor motion: {motion_deg_s:.6f} deg/s")
        print(f"Pixel scale: {pixscale_arcsec_pix:.4f} arcsec/pix")
        print(f"Motion in image: {motion_pix_s:.3f} pix/s")
        print(f"Dwell time used: {dwell_time:.6f} s")
        print(f"Magnitude brightening relative to EXPTIME scaling: {mag_brightening:.3f} mag")

    vx_init, vy_init = x2 - x1, y2 - y1
    length_init = np.hypot(vx_init, vy_init)
    if length_init > 0:
        vx_init, vy_init = vx_init / length_init, vy_init / length_init
    else:
        raise ValueError("Zadané body sú totožné.")

    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    img_sub = data - global_med
    img_sub[img_sub < 0] = 0
    h, w = data.shape
    base_angle = np.arctan2(vy_init, vx_init)

    def get_line_score(angle, offset):
        """Score a trial detector ridge orientation/offset from sampled image signal."""
        v_x, v_y = np.cos(angle), np.sin(angle)
        p_x, p_y = -v_y, v_x
        ox, oy = cx + offset * p_x, cy + offset * p_y
        t_arr = np.arange(-length_init / 2.0, length_init / 2.0, 1.0)
        ix_arr = np.round(ox + v_x * t_arr).astype(int)
        iy_arr = np.round(oy + v_y * t_arr).astype(int)
        valid = (ix_arr >= 0) & (ix_arr < w) & (iy_arr >= 0) & (iy_arr < h)
        if not np.any(valid):
            return -1
        return np.sum(img_sub[iy_arr[valid], ix_arr[valid]] ** 2)

    print("Fáza 1: Hrubé hľadanie polohy stopy...")
    best_flux, best_s_coarse, best_a_coarse = -np.inf, 0.0, base_angle
    for d_angle in np.arange(-ALIGN_ANGLE_RANGE, ALIGN_ANGLE_RANGE + 0.1, 0.5):
        a = base_angle + np.radians(d_angle)
        for s in np.arange(-ALIGN_OFFSET_RANGE, ALIGN_OFFSET_RANGE + 0.1, 1.0):
            flux_sum = get_line_score(a, s)
            if flux_sum > best_flux:
                best_flux, best_s_coarse, best_a_coarse = flux_sum, s, a

    print("Fáza 2: Jemné hľadanie a maximalizácia presnosti...")
    best_flux_fine, best_s_fine, best_a_fine = -np.inf, best_s_coarse, best_a_coarse
    for a in np.arange(best_a_coarse - np.radians(0.5), best_a_coarse + np.radians(0.51), np.radians(0.02)):
        for s in np.arange(best_s_coarse - 1.0, best_s_coarse + 1.01, 0.1):
            flux_sum = get_line_score(a, s)
            if flux_sum > best_flux_fine:
                best_flux_fine, best_s_fine, best_a_fine = flux_sum, s, a

    vx, vy = np.cos(best_a_fine), np.sin(best_a_fine)
    px, py = -vy, vx
    x0, y0 = cx + best_s_fine * px, cy + best_s_fine * py
    print("Priamka bola úspešne a vysoko presne dopasovaná.")

    diag = np.hypot(w, h)
    t_vals = np.arange(-diag, diag, 1.0)
    t_valid = [t for t in t_vals if
               -PROFILE_HALFWIDTH <= (x0 + vx * t) < w + PROFILE_HALFWIDTH and
               -PROFILE_HALFWIDTH <= (y0 + vy * t) < h + PROFILE_HALFWIDTH]
    if not t_valid:
        raise RuntimeError("Vypočítaná priamka neprechádza snímkou.")
    t_start, t_end = t_valid[0], t_valid[-1]

    t_meteor = np.arange(t_start, t_end, 1.0)
    raw_flux = np.full(len(t_meteor), np.nan)
    raw_fwhm = np.full(len(t_meteor), np.nan)
    raw_w3 = np.full(len(t_meteor), np.nan)
    raw_w5 = np.full(len(t_meteor), np.nan)
    raw_w1090 = np.full(len(t_meteor), np.nan)
    raw_gauss_fwhm = np.full(len(t_meteor), np.nan)
    raw_gauss_mu = np.full(len(t_meteor), np.nan)
    raw_gauss_sigma = np.full(len(t_meteor), np.nan)
    raw_core_fwhm = np.full(len(t_meteor), np.nan)
    raw_core_mu = np.full(len(t_meteor), np.nan)
    raw_core_sigma = np.full(len(t_meteor), np.nan)
    raw_flat_width = np.full(len(t_meteor), np.nan)
    raw_flat_mu = np.full(len(t_meteor), np.nan)
    raw_flat_wing_sigma = np.full(len(t_meteor), np.nan)
    raw_flat_fit_rms = np.full(len(t_meteor), np.nan)
    positions_pix = np.linspace(0, len(t_meteor), len(t_meteor))

    print(f"Extrahujem svetelný tok (apertúra={AP_HALFWIDTH}) a šírky profilu (profil={PROFILE_HALFWIDTH}) pozdĺž celej snímky...")
    for i, t in enumerate(t_meteor):
        cx_ex, cy_ex = x0 + vx * t, y0 + vy * t

        profile_y_wide = []
        for w_ap in np.arange(-PROFILE_HALFWIDTH, PROFILE_HALFWIDTH + 1, 1.0):
            ix, iy = int(round(cx_ex + px * w_ap)), int(round(cy_ex + py * w_ap))
            if 0 <= ix < w and 0 <= iy < h:
                profile_y_wide.append(data[iy, ix])
            else:
                profile_y_wide.append(np.nan)
        profile_y_wide = np.array(profile_y_wide)

        valid_mask_wide = np.isfinite(profile_y_wide)
        if np.sum(valid_mask_wide) > 3:
            raw_fwhm[i], _, _, _ = calc_fwhm_1d(profile_y_wide)
            raw_w3[i] = calc_threshold_width(profile_y_wide, WIDTH_SIGMA_LEVELS[0])
            raw_w5[i] = calc_threshold_width(profile_y_wide, WIDTH_SIGMA_LEVELS[1])
            raw_w1090[i] = calc_flux_percentile_width(profile_y_wide, 0.10, 0.90)

        profile_y_ap = []
        for w_ap in np.arange(-AP_HALFWIDTH, AP_HALFWIDTH + 1, 1.0):
            ix, iy = int(round(cx_ex + px * w_ap)), int(round(cy_ex + py * w_ap))
            if 0 <= ix < w and 0 <= iy < h:
                profile_y_ap.append(data[iy, ix])
            else:
                profile_y_ap.append(np.nan)
        profile_y_ap = np.array(profile_y_ap)
        valid_mask_ap = np.isfinite(profile_y_ap)
        if np.sum(valid_mask_ap) > 3:
            raw_flux[i] = np.sum(profile_y_ap[valid_mask_ap])

    cleaned_flux = raw_flux.copy()
    valid_flux_mask = np.isfinite(cleaned_flux)
    if np.sum(valid_flux_mask) > 0:
        med_filtered_flux = median_filter(np.nan_to_num(cleaned_flux, nan=0.0), size=FLUX_MEDIAN_WINDOW)
        cleaned_flux[(cleaned_flux <= 0) | (~valid_flux_mask)] = med_filtered_flux[
            (cleaned_flux <= 0) | (~valid_flux_mask)
        ]
    cleaned_flux[cleaned_flux <= 0] = np.nan

    safe_raw_flux = raw_flux.copy()
    safe_raw_flux[safe_raw_flux <= 0] = np.nan

    mags_raw = -2.5 * np.log10(safe_raw_flux / EXPTIME) + ZP
    mags_cleaned = -2.5 * np.log10(cleaned_flux / EXPTIME) + ZP

    if dwell_time is not None:
        mags_raw_corrected = -2.5 * np.log10(safe_raw_flux / dwell_time) + ZP
        mags_cleaned_corrected = -2.5 * np.log10(cleaned_flux / dwell_time) + ZP
    else:
        mags_raw_corrected = mags_raw.copy()
        mags_cleaned_corrected = mags_cleaned.copy()

    def smooth_series(arr, sigma=SMOOTH_SIGMA):
        """Interpolate across finite samples and Gaussian-smooth the legacy series, including gaps."""
        valid = np.isfinite(arr)
        out = np.full_like(arr, np.nan)
        if np.sum(valid) > 2:
            idx = np.arange(len(arr))
            interp = np.interp(idx, idx[valid], arr[valid])
            out = gaussian_filter1d(interp, sigma=sigma)
        return out

    t_proj1 = (x1 - x0) * vx + (y1 - y0) * vy
    t_proj2 = (x2 - x0) * vx + (y2 - y0) * vy
    plot_x1 = t_proj1 - t_start
    plot_x2 = t_proj2 - t_start

    seg_t_min = min(t_proj1, t_proj2)
    seg_t_max = max(t_proj1, t_proj2)
    segment_mask = (t_meteor >= seg_t_min) & (t_meteor <= seg_t_max)

    print("Fáza 3: Gaussian fit priečnych profilov iba medzi manuálne zadanými bodmi...")
    for i, t in enumerate(t_meteor):
        if not segment_mask[i]:
            continue

        cx_ex, cy_ex = x0 + vx * t, y0 + vy * t
        profile_y_wide = []
        for w_ap in np.arange(-PROFILE_HALFWIDTH, PROFILE_HALFWIDTH + 1, 1.0):
            ix = int(round(cx_ex + px * w_ap))
            iy = int(round(cy_ex + py * w_ap))
            if 0 <= ix < w and 0 <= iy < h:
                profile_y_wide.append(data[iy, ix])
            else:
                profile_y_wide.append(np.nan)
        profile_y_wide = np.array(profile_y_wide, dtype=float)

        fwhm_g, mu_g, sigma_g, _, _, _ = fit_gaussian_cross_track(profile_y_wide)
        raw_gauss_fwhm[i] = fwhm_g
        raw_gauss_mu[i] = mu_g
        raw_gauss_sigma[i] = sigma_g

        fwhm_core, mu_core, sigma_core, _, _, _ = fit_core_gaussian_cross_track(profile_y_wide)
        raw_core_fwhm[i] = fwhm_core
        raw_core_mu[i] = mu_core
        raw_core_sigma[i] = sigma_core

        if profile_model == "flat-top":
            fw, fmu, fsig, _, _, _, frms = fit_flat_top_cross_track(
                profile_y_wide, max_halfwidth=flat_max_halfwidth, psf_sigma=(stellar_fwhm_pix/2.354820045 if stellar_fwhm_pix is not None and np.isfinite(stellar_fwhm_pix) else None))
            raw_flat_width[i] = fw
            raw_flat_mu[i] = fmu
            raw_flat_wing_sigma[i] = fsig
            raw_flat_fit_rms[i] = frms

    smoothed_mags = smooth_series(mags_cleaned_corrected, sigma=SMOOTH_SIGMA)
    smoothed_fwhm = smooth_series(raw_fwhm, sigma=SMOOTH_SIGMA * 2)
    smoothed_w3 = smooth_series(raw_w3, sigma=SMOOTH_SIGMA * 2)
    smoothed_w5 = smooth_series(raw_w5, sigma=SMOOTH_SIGMA * 2)
    smoothed_w1090 = smooth_series(raw_w1090, sigma=SMOOTH_SIGMA * 2)

    gauss_good = (
        segment_mask &
        np.isfinite(raw_gauss_fwhm) &
        np.isfinite(raw_gauss_mu) &
        np.isfinite(raw_gauss_sigma) &
        (raw_gauss_fwhm >= 1.0) &
        (raw_gauss_fwhm <= 12.0) &
        (np.abs(raw_gauss_mu) <= GAUSS_MAX_CENTER_OFFSET)
    )

    raw_gauss_fwhm[~gauss_good] = np.nan
    raw_gauss_mu[~gauss_good] = np.nan
    raw_gauss_sigma[~gauss_good] = np.nan

    core_good = (
        segment_mask &
        np.isfinite(raw_core_fwhm) &
        np.isfinite(raw_core_mu) &
        np.isfinite(raw_core_sigma) &
        (raw_core_fwhm >= 1.0) &
        (raw_core_fwhm <= 8.0) &
        (np.abs(raw_core_mu) <= GAUSS_MAX_CENTER_OFFSET)
    )

    raw_core_fwhm[~core_good] = np.nan
    raw_core_mu[~core_good] = np.nan
    raw_core_sigma[~core_good] = np.nan

    smoothed_gauss_fwhm = smooth_valid_only(raw_gauss_fwhm, sigma=SMOOTH_SIGMA)
    smoothed_gauss_mu = smooth_valid_only(raw_gauss_mu, sigma=SMOOTH_SIGMA)
    smoothed_gauss_sigma = smooth_valid_only(raw_gauss_sigma, sigma=SMOOTH_SIGMA)
    smoothed_core_fwhm = smooth_valid_only(raw_core_fwhm, sigma=SMOOTH_SIGMA)
    smoothed_core_mu = smooth_valid_only(raw_core_mu, sigma=SMOOTH_SIGMA)
    smoothed_core_sigma = smooth_valid_only(raw_core_sigma, sigma=SMOOTH_SIGMA)

    flat_good = (
        segment_mask & np.isfinite(raw_flat_width) & np.isfinite(raw_flat_mu) &
        np.isfinite(raw_flat_wing_sigma) & (raw_flat_width >= 0.0) &
        (raw_flat_width <= 2.0 * flat_max_halfwidth) &
        (np.abs(raw_flat_mu) <= GAUSS_MAX_CENTER_OFFSET)
    )
    raw_flat_width[~flat_good] = np.nan
    raw_flat_mu[~flat_good] = np.nan
    raw_flat_wing_sigma[~flat_good] = np.nan
    raw_flat_fit_rms[~flat_good] = np.nan
    smoothed_flat_width = smooth_valid_only(raw_flat_width, sigma=SMOOTH_SIGMA)
    smoothed_flat_mu = smooth_valid_only(raw_flat_mu, sigma=SMOOTH_SIGMA)
    smoothed_flat_wing_sigma = smooth_valid_only(raw_flat_wing_sigma, sigma=SMOOTH_SIGMA)

    # Astrometric center source selected explicitly on the command line.
    ridge_mu = smoothed_flat_mu if profile_model == "flat-top" else smoothed_core_mu

    plot_pos = positions_pix
    bg_mag = np.nanmedian(smoothed_mags)

    base = fits_path.split("/")[-1].replace(".fits", "").replace(".fit", "")
    out_img = base + "_diff_manual.png"
    out_prof = base + "_diff_profile_full.png"
    out_width = base + "_diff_widths.png"
    out_json = base + "_diff_data.json"
    out_txt = base + "_diff_profile_full.txt"
    out_3d = None
    out_3d_html = None

    vis_data = np.clip(data, 0, thresh_val * 3)
    max_vis = np.nanmax(vis_data)
    if max_vis > 0:
        vis_data = (vis_data / max_vis * 255).astype(np.uint8)
    else:
        vis_data = np.zeros_like(data, dtype=np.uint8)
    overlay = cv2.cvtColor(vis_data, cv2.COLOR_GRAY2BGR)

    start_x, start_y = x0 + vx * t_start, y0 + vy * t_start
    end_x, end_y = x0 + vx * t_end, y0 + vy * t_end

    pt1_ap = (int(start_x + px * AP_HALFWIDTH), int(start_y + py * AP_HALFWIDTH))
    pt2_ap = (int(start_x - px * AP_HALFWIDTH), int(start_y - py * AP_HALFWIDTH))
    pt3_ap = (int(end_x - px * AP_HALFWIDTH), int(end_y - py * AP_HALFWIDTH))
    pt4_ap = (int(end_x + px * AP_HALFWIDTH), int(end_y + py * AP_HALFWIDTH))

    aperture_pts = np.array([pt1_ap, pt2_ap, pt3_ap, pt4_ap], np.int32).reshape((-1, 1, 2))
    cv2.polylines(overlay, [aperture_pts], isClosed=True, color=(0, 0, 255), thickness=VIS_THICK, lineType=cv2.LINE_AA)

    # Astrometric ridge: use the PSF-like CORE Gaussian center, not the broad/full Gaussian.
    # Keep the source index so every fitted center can later be exported with widths and WCS.
    refined_points_float = []
    refined_indices = []
    for i, t in enumerate(t_meteor):
        if not segment_mask[i] or not np.isfinite(ridge_mu[i]):
            continue
        cx_ex = x0 + vx * t
        cy_ex = y0 + vy * t
        xr = cx_ex + ridge_mu[i] * px
        yr = cy_ex + ridge_mu[i] * py
        if 0 <= xr < w and 0 <= yr < h:
            refined_points_float.append((float(xr), float(yr)))
            refined_indices.append(i)

    sigma_box_halfwidth = None
    seg_sigma = smoothed_core_sigma[segment_mask & np.isfinite(smoothed_core_sigma)]
    if len(seg_sigma) > 0:
        sigma_box_halfwidth = min(PROFILE_HALFWIDTH, SIGMA_BOX_MULTIPLIER * float(np.nanmax(seg_sigma)))

    fitted_trail = None
    fitted_trail_endpoints = None
    line_fit_tls = fit_line_tls(refined_points_float)
    if line_fit_tls is not None and len(refined_points_float) >= 2:
        tls_center, tls_dir = line_fit_tls
        p1_fit, p2_fit, _, _ = line_segment_from_points(refined_points_float, tls_center, tls_dir)
        fitted_trail_endpoints = (p1_fit, p2_fit)

        fit_points = []
        fit_len = np.hypot(*(p2_fit - p1_fit))
        n_fit = max(2, int(np.ceil(fit_len)) + 1)
        for alpha in np.linspace(0.0, 1.0, n_fit):
            pfit = p1_fit + alpha * (p2_fit - p1_fit)
            if 0 <= pfit[0] < w and 0 <= pfit[1] < h:
                fit_points.append((float(pfit[0]), float(pfit[1])))
        if len(fit_points) >= 2:
            fitted_trail = fit_points
            fit_poly = np.array([(int(round(x)), int(round(y))) for x, y in fit_points], np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [fit_poly], isClosed=False, color=(0, 255, 0), thickness=VIS_THICK + 1, lineType=cv2.LINE_AA)

    if fitted_trail is None and len(refined_points_float) >= 2:
        refined_poly = np.array([(int(round(x)), int(round(y))) for x, y in refined_points_float], np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [refined_poly], isClosed=False, color=(0, 255, 0), thickness=VIS_THICK + 1, lineType=cv2.LINE_AA)
        fitted_trail = refined_points_float

    if sigma_box_halfwidth is not None and sigma_box_halfwidth > 1 and fitted_trail is not None and len(fitted_trail) >= 2:
        if fitted_trail_endpoints is not None:
            p1_fit, p2_fit = fitted_trail_endpoints
            trail_dir = np.asarray(p2_fit) - np.asarray(p1_fit)
            trail_norm = np.hypot(trail_dir[0], trail_dir[1])
            if trail_norm > 0:
                trail_dir = trail_dir / trail_norm
                trail_px, trail_py = -trail_dir[1], trail_dir[0]
            else:
                trail_px, trail_py = px, py
        else:
            trail_px, trail_py = px, py

        box_pts_left = []
        box_pts_right = []
        for xr, yr in fitted_trail:
            xl = xr - sigma_box_halfwidth * trail_px
            yl = yr - sigma_box_halfwidth * trail_py
            xr2 = xr + sigma_box_halfwidth * trail_px
            yr2 = yr + sigma_box_halfwidth * trail_py
            if 0 <= xl < w and 0 <= yl < h:
                box_pts_left.append((int(round(xl)), int(round(yl))))
            if 0 <= xr2 < w and 0 <= yr2 < h:
                box_pts_right.append((int(round(xr2)), int(round(yr2))))

        if len(box_pts_left) >= 2 and len(box_pts_right) >= 2:
            box_poly = np.array(box_pts_left + box_pts_right[::-1], np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [box_poly], isClosed=True, color=(255, 255, 0), thickness=VIS_THICK, lineType=cv2.LINE_AA)

        out_3d, out_3d_html = make_3d_meteor_surface(
            data, w, h, fitted_trail, (trail_px, trail_py), sigma_box_halfwidth, base
        )

    out_cross_sections = plot_cross_section_samples(
        data, w, h, x0, y0, vx, vy, px, py, t_meteor, segment_mask,
        raw_gauss_fwhm, raw_gauss_mu, raw_gauss_sigma,
        raw_core_fwhm, raw_core_mu, raw_core_sigma, base, n_samples=8,
        profile_model=profile_model, flat_max_halfwidth=flat_max_halfwidth, stellar_fwhm_pix=stellar_fwhm_pix
    )

    cv2.circle(overlay, (int(x1), int(y1)), VIS_RADIUS, (0, 255, 255), -1)
    cv2.circle(overlay, (int(x2), int(y2)), VIS_RADIUS, (0, 255, 255), -1)
    cv2.imwrite(out_img, overlay)

    result_json = {
        "manual_pts": {"pt1": (x1, y1), "pt2": (x2, y2)},
        "line_fit": {"x0": x0, "y0": y0, "vx": vx, "vy": vy},
        "method": {
            "flux_measurement": "original cross-trail summed slice",
            "width_methods": [
                "FWHM at half maximum",
                "Gaussian-fit FWHM on full transverse profile (only between manually selected points)",
                "Core-only Gaussian-fit FWHM within +/-5 px around peak (only between manually selected points)",
                f"W_{int(WIDTH_SIGMA_LEVELS[0])}sigma full width above background + {WIDTH_SIGMA_LEVELS[0]} sigma",
                f"W_{int(WIDTH_SIGMA_LEVELS[1])}sigma full width above background + {WIDTH_SIGMA_LEVELS[1]} sigma",
                "W_10_90 cumulative-flux width"
            ],
            "stationary_equation": "m = ZP - 2.5*log10(F/EXPTIME)",
            "meteor_equation": "m = ZP - 2.5*log10(F/t_dwell)",
            "t_dwell_equation": "t_dwell = LONGITUDINAL_APERTURE_PIX / motion_pix_s",
            "motion_pix_equation": "motion_pix_s = motion_deg_s*3600/pixel_scale_arcsec_pix",
        },
        "gaussian_refined_trail": {
            "applied_only_between_manual_points": True,
            "gauss_init_fwhm_pix": GAUSS_INIT_FWHM,
            "gauss_max_center_offset_pix": GAUSS_MAX_CENTER_OFFSET,
            "core_fit_halfwidth_pix": CORE_FIT_HALFWIDTH,
            "sigma_box_multiplier": SIGMA_BOX_MULTIPLIER,
            "profile_model": profile_model,
            "flat_max_halfwidth_pix": flat_max_halfwidth,
            "displayed_centerline": ("straight_line_fit_through_flat_top_centers" if profile_model == "flat-top" else "straight_line_fit_through_gaussian_centers") if fitted_trail_endpoints is not None else ("polyline_through_flat_top_centers" if profile_model == "flat-top" else "polyline_through_gaussian_centers"),
            "three_d_surface_file": out_3d,
            "three_d_surface_interactive_html": out_3d_html,
            "cross_section_samples_file": out_cross_sections
        },
        "motion_correction": {
            "source": "user_supplied_deg_s" if meteor_speed_deg_s is not None else ("allsky_csv" if allsky_csv is not None else None),
            "allsky_motion_deg_s": motion_deg_s,
            "allsky_motion_arcsec_s": motion_arcsec_s,
            "pixel_scale_arcsec_pix": pixscale_arcsec_pix,
            "motion_pix_s": motion_pix_s,
            "dwell_time_s": dwell_time,
            "mag_brightening": mag_brightening,
            "longitudinal_aperture_pix": LONGITUDINAL_APERTURE_PIX
        }
    }
    if fitted_trail_endpoints is not None:
        result_json["gaussian_refined_trail"]["straight_line_segment_endpoints"] = {
            "p1": [float(fitted_trail_endpoints[0][0]), float(fitted_trail_endpoints[0][1])],
            "p2": [float(fitted_trail_endpoints[1][0]), float(fitted_trail_endpoints[1][1])],
        }

    # ----- WCS astrometry of the measured meteor ridge -----
    out_astrometry = base + "_meteor_astrometry.csv"
    out_line_wcs = base + "_meteor_fitted_line_radec.csv"
    wcs = WCS(header)
    has_celestial_wcs = bool(wcs.has_celestial)

    # Local plate scale; used for transverse residuals and widths in arcsec.
    try:
        astrom_pixscale = get_pixel_scale_arcsec_per_pix(header)
    except Exception:
        astrom_pixscale = np.nan

    # Residuals are signed distances perpendicular to the final TLS line.
    if line_fit_tls is not None:
        tls_normal = np.array([-tls_dir[1], tls_dir[0]], dtype=float)
    else:
        tls_normal = np.array([np.nan, np.nan])

    with open(out_astrometry, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([
            "sample_index", "along_t_pix", "x_pix", "y_pix", "ra_deg", "dec_deg",
            "core_mu_raw_pix", "core_mu_smooth_pix",
            "core_fwhm_raw_pix", "core_fwhm_smooth_pix",
            "core_fwhm_raw_arcsec", "core_fwhm_smooth_arcsec",
            "w10_90_pix", "w10_90_arcsec",
            "stellar_fwhm_pix", "core_to_star_fwhm_ratio", "intrinsic_core_fwhm_pix", "intrinsic_core_fwhm_arcsec",
            "tls_residual_pix", "tls_residual_arcsec",
            "profile_model", "profile_center_raw_pix", "profile_center_smooth_pix",
            "flat_width_raw_pix", "flat_width_smooth_pix", "flat_width_raw_arcsec", "flat_width_smooth_arcsec",
            "flat_left_raw_pix", "flat_right_raw_pix", "flat_psf_sigma_pix", "flat_psf_fwhm_pix", "flat_fit_rms_adu"
        ])
        for (xr, yr), i in zip(refined_points_float, refined_indices):
            if has_celestial_wcs:
                ra, dec = wcs.all_pix2world(float(xr), float(yr), 0)
                ra, dec = float(ra), float(dec)
            else:
                ra, dec = np.nan, np.nan

            if line_fit_tls is not None:
                resid_pix = float((np.array([xr, yr]) - tls_center) @ tls_normal)
            else:
                resid_pix = np.nan
            resid_arcsec = resid_pix * astrom_pixscale if np.isfinite(astrom_pixscale) else np.nan

            cf_raw = raw_core_fwhm[i]
            cf_smooth = smoothed_core_fwhm[i]
            w1090 = raw_w1090[i]
            star_fwhm = float(stellar_fwhm_pix) if stellar_fwhm_pix is not None else np.nan
            ratio = cf_smooth / star_fwhm if np.isfinite(cf_smooth) and np.isfinite(star_fwhm) and star_fwhm > 0 else np.nan
            # Gaussian deconvolution: only meaningful for the Gaussian core FWHM, not W10-90.
            intrinsic = np.sqrt(max(0.0, cf_smooth**2 - star_fwhm**2)) if np.isfinite(cf_smooth) and np.isfinite(star_fwhm) else np.nan
            writer.writerow([
                i, float(t_meteor[i]), xr, yr, ra, dec,
                raw_core_mu[i], smoothed_core_mu[i],
                cf_raw, cf_smooth,
                cf_raw * astrom_pixscale if np.isfinite(cf_raw) and np.isfinite(astrom_pixscale) else np.nan,
                cf_smooth * astrom_pixscale if np.isfinite(cf_smooth) and np.isfinite(astrom_pixscale) else np.nan,
                w1090,
                w1090 * astrom_pixscale if np.isfinite(w1090) and np.isfinite(astrom_pixscale) else np.nan,
                star_fwhm, ratio, intrinsic,
                intrinsic * astrom_pixscale if np.isfinite(intrinsic) and np.isfinite(astrom_pixscale) else np.nan,
                resid_pix, resid_arcsec,
                profile_model,
                raw_flat_mu[i] if profile_model == "flat-top" else raw_core_mu[i],
                ridge_mu[i],
                raw_flat_width[i], smoothed_flat_width[i],
                raw_flat_width[i] * astrom_pixscale if np.isfinite(raw_flat_width[i]) and np.isfinite(astrom_pixscale) else np.nan,
                smoothed_flat_width[i] * astrom_pixscale if np.isfinite(smoothed_flat_width[i]) and np.isfinite(astrom_pixscale) else np.nan,
                raw_flat_mu[i] - 0.5*raw_flat_width[i] if np.isfinite(raw_flat_mu[i]) and np.isfinite(raw_flat_width[i]) else np.nan,
                raw_flat_mu[i] + 0.5*raw_flat_width[i] if np.isfinite(raw_flat_mu[i]) and np.isfinite(raw_flat_width[i]) else np.nan,
                raw_flat_wing_sigma[i],
                2.354820045*raw_flat_wing_sigma[i] if np.isfinite(raw_flat_wing_sigma[i]) else np.nan,
                raw_flat_fit_rms[i]
            ])

    # Sample the FINAL straight TLS centerline and transform it to RA/Dec.
    with open(out_line_wcs, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["line_index", "x_pix", "y_pix", "ra_deg", "dec_deg"])
        if fitted_trail is not None:
            for k, (xf, yf) in enumerate(fitted_trail):
                if has_celestial_wcs:
                    ra, dec = wcs.all_pix2world(float(xf), float(yf), 0)
                    ra, dec = float(ra), float(dec)
                else:
                    ra, dec = np.nan, np.nan
                writer.writerow([k, xf, yf, ra, dec])

    result_json["astrometry"] = {
        "center_definition": "core_gaussian_mu",
        "centerline_fit": "TLS/PCA straight line through smoothed core-Gaussian centers",
        "fits_wcs_available": has_celestial_wcs,
        "pixel_scale_arcsec_pix": float(astrom_pixscale) if np.isfinite(astrom_pixscale) else None,
        "meteor_astrometry_csv": out_astrometry,
        "fitted_line_radec_csv": out_line_wcs,
        "n_core_centers": len(refined_points_float),
        "stellar_fwhm_pix_for_comparison": float(stellar_fwhm_pix) if stellar_fwhm_pix is not None else None,
        "stellar_fwhm_source": stellar_fwhm_source,
        "stellar_psf_nstars": stellar_psf_nstars,
        "flat_width_definition": "intrinsic top-hat width before convolution with stellar Gaussian PSF; do not deconvolve again",
    }

    with open(out_json, "w") as f:
        json.dump(result_json, f, indent=2)

    plt.figure(figsize=(14, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plt.plot(plot_pos, mags_raw, color='gray', alpha=0.2, label='Raw / EXPTIME')
        plt.plot(plot_pos, mags_cleaned, color='orange', alpha=0.35, label='Cleaned / EXPTIME')
        plt.plot(plot_pos, mags_cleaned_corrected, color='royalblue', alpha=0.7, label='Cleaned / dwell time')
        plt.plot(plot_pos, smoothed_mags, color='blue', linewidth=2.5, label='Smoothed corrected profile')
        plt.axhline(y=bg_mag, color='red', linestyle='--', alpha=0.5, label=f'Odhad pozadia ({bg_mag:.1f} mag)')
        plt.axvline(x=plot_x1, color='green', linestyle='-', linewidth=2.0, label='Naklikaný bod 1')
        plt.axvline(x=plot_x2, color='magenta', linestyle='-', linewidth=2.0, label='Naklikaný bod 2')

    plt.gca().invert_yaxis()
    plt.xlabel('Pozícia pozdĺž celej priamky na snímke [pixel]')
    plt.ylabel('Magnitúda')
    plt.title(f'Úplný profil jasu meteoru - {base}')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_prof, dpi=200)
    plt.close()

    plt.figure(figsize=(14, 6))
    core_plot_raw = raw_core_fwhm.copy()
    core_plot_smooth = smoothed_core_fwhm.copy()
    w1090_plot_raw = raw_w1090.copy()
    w1090_plot_smooth = smoothed_w1090.copy()

    core_plot_raw[~segment_mask] = np.nan
    core_plot_smooth[~segment_mask] = np.nan
    w1090_plot_raw[~segment_mask] = np.nan
    w1090_plot_smooth[~segment_mask] = np.nan

    if profile_model == "flat-top":
        plt.plot(plot_pos, w1090_plot_raw, color='lightgray', alpha=0.35, label='Surové W$_{10-90}$')
        plt.plot(plot_pos, w1090_plot_smooth, color='black', linewidth=2.2, label='Vyhladené W$_{10-90}$')
    plt.plot(plot_pos, core_plot_raw, color='lightskyblue', alpha=0.35, label='Surové FWHM jadra (Gaussian)')
    plt.plot(plot_pos, core_plot_smooth, color='blue', linewidth=2.5, label='Vyhladené FWHM jadra (Gaussian)')
    if profile_model == "gaussian" and stellar_fwhm_pix is not None and np.isfinite(stellar_fwhm_pix):
        plt.axhline(stellar_fwhm_pix, color='gray', linestyle='--', linewidth=1.5,
                    label=f'Stelárny PSF $FWHM_\\perp$ = {stellar_fwhm_pix:.2f} px')
    if profile_model == "flat-top":
        flat_plot_raw = raw_flat_width.copy(); flat_plot_raw[~segment_mask] = np.nan
        flat_plot_smooth = smoothed_flat_width.copy(); flat_plot_smooth[~segment_mask] = np.nan
        plt.plot(plot_pos, flat_plot_raw, color='navajowhite', alpha=0.45, label='Surová šírka flat-top')
        plt.plot(plot_pos, flat_plot_smooth, color='darkorange', linewidth=2.5, label='Vyhladená šírka flat-top')
    plt.axvline(x=plot_x1, color='green', linestyle='-', linewidth=2.0, label='Naklikaný bod 1')
    plt.axvline(x=plot_x2, color='magenta', linestyle='-', linewidth=2.0, label='Naklikaný bod 2')

    width_arrays = [core_plot_raw[np.isfinite(core_plot_raw)]]
    if profile_model == "flat-top":
        width_arrays.append(w1090_plot_raw[np.isfinite(w1090_plot_raw)])
        width_arrays.append(flat_plot_raw[np.isfinite(flat_plot_raw)])
    elif stellar_fwhm_pix is not None and np.isfinite(stellar_fwhm_pix):
        width_arrays.append(np.array([stellar_fwhm_pix]))
    valid_widths = np.concatenate([a for a in width_arrays if len(a)]) if any(len(a) for a in width_arrays) else np.array([])

    if len(valid_widths) > 0:
        ymax = np.nanpercentile(valid_widths, 98) * 1.2
        ymax = max(ymax, np.nanmax(valid_widths) * 1.03)
        plt.ylim(0, ymax)
    else:
        plt.ylim(0, 12)

    xmin = max(0, min(plot_x1, plot_x2) - 250)
    xmax = max(plot_x1, plot_x2) + 250
    plt.xlim(xmin, xmax)

    plt.xlabel('Pozícia pozdĺž celej priamky na snímke [pixel]')
    plt.ylabel('Šírka [pixel]')
    plt.title((f'Gaussian FWHM jadra meteoru - {base}' if profile_model == 'gaussian' else f'Jadro vs. plná šírka meteoru - {base}'))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_width, dpi=200)
    plt.close()

    with open(out_txt, "w") as f:
        f.write("# Pos_px Mag_RawEXPT Mag_CleanEXPT Mag_RawDwell Mag_CleanDwell Mag_Smoothed FWHM GaussianFWHM GaussianMu GaussianSigma W3sigma W5sigma W10_90 FlatWidth FlatMu FlatWingSigma FlatFitRMS\n")
        for i in range(len(plot_pos)):
            vals = [
                plot_pos[i],
                mags_raw[i],
                mags_cleaned[i],
                mags_raw_corrected[i],
                mags_cleaned_corrected[i],
                smoothed_mags[i],
                raw_fwhm[i],
                raw_gauss_fwhm[i],
                raw_gauss_mu[i],
                raw_gauss_sigma[i],
                raw_core_fwhm[i],
                raw_core_mu[i],
                raw_core_sigma[i],
                raw_w3[i],
                raw_w5[i],
                raw_w1090[i],
                raw_flat_width[i], raw_flat_mu[i], raw_flat_wing_sigma[i], raw_flat_fit_rms[i],
            ]
            line = []
            for j, v in enumerate(vals):
                if j == 0:
                    line.append(f"{v:.2f}")
                else:
                    line.append(f"{v:.4f}" if np.isfinite(v) else "NaN")
            f.write(" ".join(line) + "\n")

    print(f"Hotovo. Výstupy uložené pre: {base}")
    print(f"  Width plot: {out_width}")
    print(f"  Meteor astrometry CSV: {out_astrometry}")
    print(f"  Fitted line RA/Dec CSV: {out_line_wcs}")
    if out_3d is not None:
        print(f"  3D surface plot: {out_3d}")
    if out_3d_html is not None:
        print(f"  Interactive 3D HTML: {out_3d_html}")
    if out_cross_sections is not None:
        print(f"  Cross-section profiles: {out_cross_sections}")
    return out_img, out_prof, out_width, out_json, out_txt, out_3d, out_3d_html, out_cross_sections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Meteor trail cross-section astrometry: Gaussian core or flat-top + Gaussian wings")
    parser.add_argument("fits",
                        help="Input FITS image. A .fits.fz file is funpacked automatically.")
    parser.add_argument("--allsky-csv", default=None,
                        help="Optional all-sky CSV for meteor speed / dwell-time photometry.")
    parser.add_argument("--meteor-speed-deg-s", type=float, default=None,
                        help="Optional meteor angular speed in deg/s.")
    parser.add_argument("--stellar-fwhm", type=float, default=None,
                        help="Optional fixed stellar PSF FWHM in pixels. If omitted: manual mode estimates it from stars; automatic flat-top fits use a free PSF width.")
    parser.add_argument("--profile-model", choices=["adaptive", "gaussian", "flat-top"], default=None,
                        help="Automatic default: adaptive Gaussian/flat-top; manual default: Gaussian core.")
    parser.add_argument("--flat-max-halfwidth", type=float, default=55.0,
                        help="Maximum fitted flat-top half-width in pixels (default 55; profile extraction is +/-60 px).")
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--auto',action='store_true',help='Automatic Hough detection and local astrometry (default)')
    selection.add_argument('--manual',action='store_true',help='Legacy interactive selection and full photometry/diagnostics')
    parser.add_argument('--output-dir',help='Automatic output directory; default outputs/<image>/auto')
    parser.add_argument('--preview-size',type=int,default=2048,help='Maximum detection preview dimension')
    parser.add_argument('--sample-step',type=float,default=4.,help='Full-resolution along-trail sample spacing, pixels')
    parser.add_argument('--candidate-index',type=int,default=0,help='Ranked long-streak candidate, zero-based')
    parser.add_argument('--min-trail-fraction',type=float,default=.12,help='Minimum Hough segment length as a fraction of preview size')
    parser.add_argument('--min-trail-length',type=float,default=2000.,help='Minimum accepted trail length in FULL-RESOLUTION pixels (default 2000)')
    parser.add_argument('--detection-sigma',type=float,default=4.,help='Preview residual threshold above local background')
    parser.add_argument('--extend-pixels',type=float,default=0.,help='Diagnostic great-circle extension beyond EACH fitted end, pixels; default off')
    parser.add_argument('--extension-step',type=float,default=20.,help='Along-track spacing of diagnostic cross-sections, pixels')
    parser.add_argument('--extension-stack',type=int,default=9,help='Odd number of along-track pixel samples averaged per diagnostic profile')
    args = parser.parse_args()
    args.profile_model=args.profile_model or ("gaussian" if args.manual else "adaptive")
    if args.manual and args.extend_pixels:
        parser.error("Endpoint extrapolation diagnostics require automatic mode")
    if args.manual and args.profile_model=="adaptive":
        parser.error("Adaptive model selection is available in automatic mode")
    if not args.manual:
        if args.allsky_csv is not None or args.meteor_speed_deg_s is not None:
            parser.error('Automatic mode currently exports astrometry only; --manual retains dwell-time photometry')
        from automatic_trail import run_automatic
        stem=Path(args.fits).name
        for suffix in ['.fz','.fits','.fit','.FITS','.FIT']:
            if stem.endswith(suffix): stem=stem[:-len(suffix)]
        directory=args.output_dir or str(Path('outputs')/stem/'auto')
        try:
            run_automatic(args.fits,output_dir=directory,preview_size=args.preview_size,
                sample_step=args.sample_step,candidate_index=args.candidate_index,
                min_length_fraction=args.min_trail_fraction,threshold_sigma=args.detection_sigma,min_length_pixels=args.min_trail_length,
                profile_model=args.profile_model,stellar_fwhm=args.stellar_fwhm,
                flat_max_halfwidth=args.flat_max_halfwidth,
                gaussian_fitter=fit_core_gaussian_cross_track,flat_fitter=fit_flat_top_cross_track,
                extend_pixels=args.extend_pixels,extension_step=args.extension_step,extension_stack=args.extension_stack)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        raise SystemExit(0)
    if args.output_dir:
        parser.error('--output-dir is available in automatic mode; legacy manual outputs go to the working directory')

    input_path = args.fits
    if input_path.lower().endswith(".fz"):
        fits_path = input_path[:-3]
        subprocess.run(["funpack", "-O", fits_path, input_path], check=True)
    else:
        fits_path = input_path

    bod_1, bod_2 = select_points_interactively(fits_path)
    run_meteor_pipeline(
        fits_path, bod_1, bod_2,
        allsky_csv=args.allsky_csv,
        meteor_speed_deg_s=args.meteor_speed_deg_s,
        stellar_fwhm_pix=args.stellar_fwhm,
        profile_model=args.profile_model,
        flat_max_halfwidth=args.flat_max_halfwidth,
    )
