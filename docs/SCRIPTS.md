# Script guide

Supply a calibrated ATLAS FITS image with WCS, original processed AMOS XML and a compatible trajectory TSV containing station-to-meteor ranges. None of these input observations is distributed here. Angles, epochs, station conventions and flux units must be checked before combining products.

## Processing order

1. `meteor_trail_astrometry_adaptive.py`: automatic long-trail detection, native-resolution centres and an initial great-circle fit. Inspect the diagnostics before continuing; use `--manual` only when needed.
2. `fit_meteor_great_circle.py`: standalone celestial fit or refit of the centroid CSV.
3. `select_amos_station.py`: identify the station using XML directions and cadence. Station numbers are event-local, not fixed site identities.
4. `meteor_parallax.py`: compute finite-distance observer transfer using supplied ranges. The XML overlay reconstructs directions at their frame epochs; the preparation stage joins compatible geometry products.
5. `measure_meteor_widths.py`: measure transverse profiles at associated frames and along the trail. See [width definitions](TRAIL_WIDTHS.md) for the required CSV products and example commands.
6. `meteor_photometry.py`: extract signed slice flux and native c-band magnitudes using width metadata and XML-derived local rates. Select one event with `--events EVENT --adaptive --step 1`; `--root` points to the analysis workspace. Inputs follow the existing `outputs/EVENT/` schema. The adaptive aperture uses a narrow-profile rule except for the documented 0785 broad-plateau case; new broad events require explicit review of that choice. Without `--adaptive`, fixed apertures are compared. Combined frame products are written as `reports/photometry[_adaptive]/photometry_at_amos.csv`.
7. `export_amos_gcr_ufo_xml_compatible.py`: export projected ATLAS positions using source XML frame times and its coordinate convention. Dense interpolated/extrapolated timing models are not part of this public release.

Run CLI stages with `--help` for flags. `meteor_angular_velocity.py` computes spherical interval rates from a supplied CSV: `python3 src/meteor_angular_velocity.py POSITIONS.csv --output RATES.csv`. Defaults use `time_s`, `corrected_ra_deg`, `corrected_dec_deg` and optional `station`; column names can be overridden. It also provides the library routine used by photometry. Core image analysis, parallax, width and export commands accept explicit inputs. Library modules have no independent CLI.

## Physical interpretation

Use the unprojected corrected positions to assess registration: projection lies on the GCR by construction. Adopted ranges come from multi-station solutions, not the short ATLAS–AMOS baseline. Coordinate epochs must be transformed consistently.

Widths describe optical emission under adopted stellar PSF, pupil and focus assumptions. A plateau alone does not prove saturation; native-threshold flags prevent intrinsic fitting where applicable. Profile-fit errors omit range and optical-model systematics.

Photometry converts signed flux per spatial slice to a rate using the local dwell time. It assigns no magnitude outside the associated AMOS arc or where native saturation invalidates recovery. Formal extraction is not total photometric calibration. The optional nominal c-to-V offset does not account for a meteor's emission spectrum or AMOS response.

## Module index

See the [associated paper](../README.md#associated-paper) for scientific context. Each module documents its algorithm and assumptions.

| Module | Purpose |
| --- | --- |
| [automatic_trail.py](../src/automatic_trail.py) | Detect long meteor candidates and measure full-resolution trail astrometry. |
| [endpoint_diagnostics.py](../src/endpoint_diagnostics.py) | Inspect image signal beyond the fitted ATLAS great-circle endpoints. |
| [export_amos_gcr_ufo_xml_compatible.py](../src/export_amos_gcr_ufo_xml_compatible.py) | Export AMOS-timed ATLAS great-circle positions in a UFOAnalyzer XML container. |
| [fit_meteor_great_circle.py](../src/fit_meteor_great_circle.py) | Fit an unweighted spherical great circle to measured meteor centroids. |
| [measure_meteor_widths.py](../src/measure_meteor_widths.py) | Measure transverse optical widths along an ATLAS trail and at AMOS-timed points. |
| [meteor_angular_velocity.py](../src/meteor_angular_velocity.py) | Measure interval-averaged angular speeds from adjacent meteor directions. |
| [meteor_parallax.py](../src/meteor_parallax.py) | Compute finite-distance two-site parallax from a supplied meteor trajectory. |
| [meteor_photometry.py](../src/meteor_photometry.py) | Measure signed ATLAS trail flux and c-band magnitudes using XML angular rates. |
| [meteor_trail_astrometry_adaptive.py](../src/meteor_trail_astrometry_adaptive.py) | Extract ATLAS meteor astrometry automatically, with a legacy manual mode. |
| [photometric_bands.py](../src/photometric_bands.py) | Apply the nominal MPC ATLAS c-to-V magnitude offset. |
| [prepare_amos_atlas_parallax_station.py](../src/prepare_amos_atlas_parallax_station.py) | Prepare selected-station, ATLAS-view ICRS positions for GCR registration. |
| [select_amos_station.py](../src/select_amos_station.py) | Select the event-local TSV station corresponding to the supplied AMOS XML. |

## Visualization

- [overlay_atlas_meteor.py](../visualization/overlay_atlas_meteor.py): Overlay measured detector centroids and the ICRS great-circle fit on FITS.
- [overlay_atlas_with_amos_xml.py](../visualization/overlay_atlas_with_amos_xml.py): Predict ATLAS-view AMOS directions and overlay them with the measured trail.
- [plot_amos_gcr_parallax_station.py](../visualization/plot_amos_gcr_parallax_station.py): Plot selected-station ICRS predictions and supplied uncertainty near the GCR.

Run plotting scripts as commands; some execute their CLI when imported.
