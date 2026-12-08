# ATLAS–AMOS meteor analysis pipeline

Python tools to detect long meteor trails in calibrated ATLAS images, measure their astrometry, compare them with AMOS video positions, and extract transverse widths and photometry.

## Associated paper

**“Simultaneous ATLAS and AMOS meteor observations: identification, astrometry and trail widths”** — Martin Čulák, Peter Vereš, Juraj Tóth, Pavol Matlovič, Larry Denneau, Emanuel Gafton and Miguel R. Alarcón.

See [CITATION.bib](CITATION.bib) for the provisional manuscript reference. Publication metadata will be added when available. Cite the paper and record the code commit used. The manuscript itself is not included.

## Installation

Use Python 3.10 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Processing

1. Detect the trail and extract native-resolution astrometric centres.
2. Fit its great circle in celestial coordinates.
3. Identify the physical AMOS station and transfer its positions to the ATLAS site using trajectory ranges.
4. Inspect the corrected positions and their offsets from the fitted trail.
5. Measure transverse profiles and photometry, or export projected ATLAS astrometry in XML.

Start with:

```sh
python3 src/meteor_trail_astrometry_adaptive.py IMAGE.fits --auto --output-dir outputs/EVENT
python3 src/meteor_trail_astrometry_adaptive.py --help
```

The first command handles trail extraction and the initial great-circle fit. The remaining stages require the processed AMOS XML and compatible trajectory ranges, supplied separately. This repository provides individual stages, not a fully unattended workflow. See [the script guide](docs/SCRIPTS.md), [station selection](docs/STATION_SELECTION.md) and [width definitions](docs/TRAIL_WIDTHS.md).

## Interpretation

A projected position lies on the great circle by construction; assess agreement using the unprojected corrected direction. Optical emission widths are not meteoroid diameters. Finite-distance defocus, saturation, aperture losses and delayed emission affect interpretation. Photometry uses local apparent angular rates within the associated AMOS span; it does not recover saturated flux or supply times outside that span. A nominal c-to-V offset is not a meteor-specific colour calibration.

## Public content

Only the core analysis code, documentation, synthetic tests and approved association catalogue are included. `data/AMOS_ATLAS_HK_matches.csv` contains 287 unique candidate pairs, including 213 confirmed meteors and 49 confirmed double-station events; flags distinguish candidates from confirmations.

Original observations, trajectory solutions, generated results, manuscript materials, orbit comparisons and exploratory scripts are not distributed. Obtain input data separately from their owners. See [release scope](docs/PUBLIC_RELEASE.md).

## Tests and licence

```sh
pip install pytest
python3 -m pytest tests
```

A software licence still needs to be selected by the authors/rightsholders before public release. Public visibility alone does not grant a software licence.
