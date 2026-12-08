# Optical trail widths at AMOS-timed ATLAS positions

The independent `src/measure_meteor_widths.py` stage measures cross-sections at
the projected AMOS positions and at regular intervals along the measured ATLAS
arc. It reuses the existing FITS scaling, WCS arc and elliptical stellar-PSF
estimator. It does not change astrometry, parallax, timing or the synthetic XML.
Run it after the event's normal pipeline. Width products go into a separate
`widths/` directory.

## Run the bolide

```bash
python3 src/measure_meteor_widths.py \
  data/02a60586o0785c.fits \
  outputs/0785/02a60586o0785c_meteor_great_circle_radec.csv \
  outputs/0785/02a60586o0785c_amos_gcr_intersections.csv \
  outputs/0785/02a60586o0785c_parallax_HK.csv \
  --model top-hat --width-definition plateau --output-dir outputs/0785/widths
```

For 0930:

```bash
python3 src/measure_meteor_widths.py \
  data/02a59194o0930c.fits \
  outputs/0930/02a59194o0930c_meteor_great_circle_radec.csv \
  outputs/0930/02a59194o0930c_amos_gcr_intersections.csv \
  outputs/0930/02a59194o0930c_parallax_HK.csv \
  --output-dir outputs/0930/widths
```

Options include `--model auto|gaussian|top-hat`, `--stellar-fwhm PIXELS`,
`--halfwidth 180`, `--step 60`, `--stack 5`, `--saturation ADU`,
`--aperture-m 0.5`, and `--obstruction-ratio 0`. The last two describe an
entrance-pupil model, not a ray-traced model of the real ATLAS telescope.
The default unobscured pupil is explicitly an approximation. If appropriate
instrument parameters become available, compare alternative obstruction values.
Do not reuse LSST's or SDSS's obstruction ratios for ATLAS.

## Width definitions and fitting

Gaussian intrinsic width is **source FWHM**. For a plateau, intrinsic width is
**the full width of a one-dimensional uniform top-hat source**, before convolution.
These definitions differ and the selected model is included in each CSV row.
`auto` selects the fit with smaller RMS over the same local fitting window;
it is a morphology heuristic, not a rigorous model-selection probability.

The fit is performed on full-resolution cross-sections, following the local
normal to the WCS-projected great circle. Five adjacent along-trail profiles
are averaged by default. A local linear background is fitted, and the initial
background/noise is estimated in the outer 20 percent of the transverse window.
The core fitting half-window is 1.5 times the observed FWHM, at least 8 pixels
and at most 80 percent of the profile half-window. This avoids letting diffuse
wings replace a narrow core with an artificially broad Gaussian. Plateau fits
include the plateau edges. A wider window can be requested with `--halfwidth`.
Fit residuals, peak mismatch, parameter limits and formal width significance
are checked. Profiles with missing wings or low signal are rejected.

Observed FWHM and connected widths above background +2 and +3 robust MAD sigma
are retained separately. Threshold widths depend on brightness, background and
diffuse emission. **They are not deconvolved and must not be interpreted as
source diameters.** The diagnostic FWHM uses the outer-background estimate;
for core-plus-halo profiles this is distinct from the local fitted core width.

## Stellar PSF and finite-distance defocus

Bektešević, Vinković, Rasmussen & Ivezić (2018), *Linear feature detection
algorithm for astronomical surveys – II. Defocusing effects on meteor tracks*,
MNRAS **474**, 4837–4854,
[doi:10.1093/mnras/stx3085](https://doi.org/10.1093/mnras/stx3085),
[arXiv:1707.07223](https://arxiv.org/abs/1707.07223), derives the cross-track
projection of an annular defocused pupil (equation 6). We adapt that geometric
kernel to a known ATLAS-to-meteor range and convolve it with the source and
empirical stellar Gaussian PSF:

```text
profile = local background + source * stellar PSF * finite-distance defocus
outer angular defocus radius = aperture diameter / (2 * ATLAS range)
```

The normalized projected pupil is integrated with subpixel Gauss-Chebyshev
quadrature; its radius is not rounded to detector pixels. A central obstruction
is represented by area-weighted subtraction of the inner projected disk.
The model assumes the telescope is focused at infinity, uniformly illuminated
circular/annular entrance pupil and geometric defocus. We use Gaussian or
one-dimensional top-hat sources, not the paper's full suite of meteor-head
surface-brightness models. This is an adaptation of equation 6, **not** the
paper's instrument-specific LSST/SDSS simulations or a validated ATLAS optical
calibration. A central dip is not required for detection in our implementation.

The documented ATLAS aperture is 0.5 m:
[ATLAS technical specifications](https://atlas.fallingstar.com/specifications.php).
Local angular pixel scales are measured across the full WCS, rather than using
a fixed 1.86 arcsec/pixel for the whole field. For the 0785 intersections, the
0.5 m pupil's full angular extent is about 1.89–1.98 arcsec. This number is
kernel support diameter, **not a Gaussian FWHM**; it is never subtracted as one.

Stellar PSFs are estimated in sixteen 512-pixel tiles, excluding saturated
pixels and stars near the meteor. The existing estimator fits elliptical
Gaussian covariances projected perpendicular to the trail chord and rejects
poor, elongated or implausible stars. Each meteor profile uses the median of
the three nearest reliable tile measurements; stellar counts and tile scatter
are saved. The global chord direction approximates the local cross-trail
orientation for the stellar projection. `--stellar-fwhm` overrides this estimate.
PSF variation with field and brightness remains a systematic uncertainty;
this is not yet a per-star empirical brightness-bloom calibration.

## What we use from Stokan et al.

Stokan, Campbell-Brown, Brown, Hawkes, Doubova & Weryk (2013), *Optical trail
widths of faint meteors observed with the Canadian Automated Meteor Observatory*,
MNRAS **433**, 962–975,
[doi:10.1093/mnras/stt779](https://doi.org/10.1093/mnras/stt779), separates
observed threshold widths, Gaussian-fit threshold widths and FWHM (section 3.2).
It calibrates brightness-dependent instrumental broadening with stars (section
3.3), and converts corrected angular widths using the observing station's
range (equation 12). Those distinctions motivate our separate width columns,
stellar checks, and station-specific range conversion.

Their empirical linear subtraction in equations 7–9 is **not** copied as a
universal deconvolution law. For Gaussian convolution, variances add; for a
top-hat the fitted source width is already before blur. We instead fit the
forward-convolved source, PSF and defocus kernel, without correcting twice.
Their threshold is background mean +2 sigma; our +2 and +3 MAD-sigma diagnostics
are not identical statistical thresholds or a replication of the CAMO method.
Brightness-matched stellar calibration and its bootstrap uncertainty are future
work. CAMO's instrument-specific hyperfocal and bloom corrections cannot simply
be transplanted to ATLAS.

The paper also discusses interpolation, PSF and motion-smear uncertainty.
Our formal fit errors exclude correlated interpolation and are **not total
physical-width uncertainties**. Range, PSF, pupil geometry and residual smearing
must be assessed for publication. Their 1/sin(perspective angle) correction
applies to **along-trail lengths**, not the transverse width conversion; we do
not apply it to transverse widths. Their short video frames and ATLAS's long
exposure sample emission differently. Broad emission may include wake and
persistent radiation, so our result is an optical luminous width, not a solid
meteoroid diameter or necessarily an instantaneous head width.

## Saturation policy

Any raw image pixel contributing to the extracted strip at or above the FITS
`SATURATE` threshold excludes the **whole cross-section** from intrinsic-width
fitting and physical-width output. This check is made before interpolation and
averaging can hide a high pixel value. Observed widths remain diagnostic;
no fit to unsaturated wings is used to recover a saturated core. A nearby
saturated star can also veto a strip conservatively. `SATURATE` is a header
quality threshold, not necessarily the stored digital maximum (65535).

For 0785 the threshold is 49,391 scaled ADU. Frames 50–54 are excluded and their
physical-width fields are blank. Frame 55 is below that threshold; its current
conditional top-hat fitted luminous width is approximately **1.46 m** (top-hat full source width), under the stated
PSF, source-shape and optical assumptions. This is a preliminary model estimate,
not a calibrated diameter measurement. At frame 50 the observed FWHM is about
56.2 pixels or 103.9 arcsec; this is a saturation-affected diagnostic and is
not converted into a claimed luminous diameter.

## Range and physical conversion

Ranges are joined to AMOS positions by station and original TSV time. The code
uses `range_station2_km` from the parallax table: the range **from ATLAS**, not
AMOS and not meteor altitude. Exact ranges are used at the intersections.
Along-trail diagnostic samples interpolate range only between the bracketing
AMOS positions; no range is extrapolated beyond them.

```text
angular source width = intrinsic pixels * local angular scale
transverse width [m] = 2 * range_ATLAS [m] * tan(angular width / 2)
```

The angular width is in radians. For these small angles this is equivalent to
range times angular width. A status of `conditional_width` means only that the
model passed numerical/quality checks. It does not certify the source model,
stellar calibration, range accuracy or optics. Saturated, unresolved, incomplete,
low-signal and poor-model profiles have no intrinsic physical-width value.

## Products

- `*_trail_widths.csv`: regular samples plus intersections, units, range provenance and quality flags.
- `*_width_at_amos.csv`: one row per exported AMOS-timed intersection.
- `*_width_cross_sections.csv`: full sampled profiles and accepted model curves.
- `*_width_stellar_tiles.csv`: field PSF tile measurements and star counts.
- `*_width_metadata.json`: inputs, settings, definitions and model limitations.
- `*_trail_widths.png`: widths along the trail with saturation exclusions.
- `*_width_at_amos_profiles.png`: measured cross-sections, fits and saturation thresholds.

Tests check pupil normalization/variance, Gaussian and top-hat source-width
recovery, saturation veto before stacking, incomplete profiles and rejection of
broad-wing bias in a narrow core. These are algorithm checks; they do not
validate the real telescope's optical response.

## Bolide plateau measurement

The 0785 run uses `--model top-hat --width-definition plateau`: the meteor source is never fitted as a Gaussian in this mode. A Gaussian stellar PSF is still used as instrumental blur in the top-hat convolution. The primary reported width is the observed plateau edge-to-edge width at 80 percent of the background-subtracted peak (`--plateau-fraction 0.8`). A Gaussian profile is not used to define that observed width.

The bright plateau is measured even when saturated, but its geometric metre equivalent is marked `saturation_affected_observed`; it is not an independently PSF-corrected intrinsic luminous width. Native saturation still prevents intrinsic fits. The unsaturated profile can receive a top-hat source fit; it is not forced to be broad if the data are narrow. `plateau_broad_relative_to_psf` distinguishes a wide plateau from a narrow high-level profile width.

The dedicated `outputs/0785/widths/02a60586o0785c_plateau_width_at_amos.csv` gives plateau pixels, arcseconds, ATLAS range, observed geometric size and quality flags. The same values are in the primary `reported_width_*` columns of the main width CSV. At frame 50 the 80-percent width is approximately 53.1 pixels, 98.2 arcsec, or an observed equivalent of 26.0 m. Saturation prevents interpreting that value as a calibrated source diameter.
