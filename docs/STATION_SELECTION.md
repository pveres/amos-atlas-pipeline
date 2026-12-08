## Automatic AMOS station selection

Station numbers are local to each event. Identify the TSV station corresponding
to the supplied AMOS XML using frame cadence and azimuth/elevation:

```bash
STATION=$(python3 src/select_amos_station.py \
  data/masterFile_02a59194o0930.tsv \
  --xml-tolerance-arcsec 40 \
  --source-xml data/M20201211_144451_amos-hk_A_02a59194o0930.xml) || exit 1
```

This event selects station **0**; meteor 0983 selects station **0**. Use
`--station "$STATION"` in the subsequent commands instead of a hardcoded number.
The selector prints only the number to stdout and diagnostic comparisons to
stderr. Missing or ambiguous matches return a nonzero exit status. XML matching
identifies the XML station; it does not establish that the event matches ATLAS.

Without XML, select by median spherical separation from the finite ATLAS arc:

```bash
STATION=$(python3 src/select_amos_station.py \
  data/master_02a59194o0983c.tsv \
  --gcr-csv outputs/0983/02a59194o0983c_meteor_great_circle_radec.csv \
  --obstime 2020-12-11T15:20:03) || exit 1
```

This fallback converts assumed FK5-of-date TSV coordinates to ICRS, handles RA
wraparound and rejects the opposite side of the great circle. Defaults require
median distance <= 0.5 degrees and a gap >= 0.1 degrees to the next station
(`--max-distance-deg`, `--min-gap-deg`). These are selection safeguards, not
scientifically validated attribution thresholds. Parallax can make proximity
ambiguous; prefer XML identity when available.

**Geometry for a new site:** use `meteor_parallax.py --source-xml` to read the
verified source observatory coordinates. Both 0930 and 0983 use AMOS-HK. The
corrected 0930 XML differs from TSV directions by at most 29.228 arcsec, so this
example explicitly permits 40 arcsec. Default XML station matching remains
1 arcsec; ambiguity is still rejected. The overlay command also accepts
`--xml-tolerance-arcsec` (its default is 3.6 arcsec). When accepting rounded or
recalibrated XML directions, verify cadence and station separation and retain
XML directions as the astrometry source; the TSV supplies ranges.
