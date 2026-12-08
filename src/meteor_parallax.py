#!/usr/bin/env python3
"""Compute finite-distance two-site parallax from a supplied meteor trajectory.

For each selected TSV station row, construct the meteor point as range times
line-of-sight in the source local East/North/Up frame. Subtract the baseline to
view that same point from ATLAS. Compare exact angular offsets with the usual
first-order transverse-baseline/range approximation, and decompose them along
and perpendicular to the neighbouring trajectory directions.

Slant ranges and internal baseline vectors are km; site heights/baseline inputs
are metres, azimuth/altitude degrees, and output parallax arcseconds (comparison
residuals mas). Azimuth is internally clockwise from north; the TSV default is
south-zero and is shifted by 180 degrees. Baseline points source -> ATLAS.
Source and ATLAS site heights are assumed to share a compatible vertical datum.

Use --source-xml to verify the event-local station and read its physical site,
otherwise the fixed AMOS-Haleakala site is assumed. This uses supplied ranges,
not independently inferred distances or a new trajectory. Run with a master TSV,
--station and --output; see docs/SCRIPTS.md and docs/STATION_SELECTION.md.

Related manuscript and attribution: see README.md#associated-paper and CITATION.bib.
"""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd

ARCSEC_PER_RAD = 206264.80624709636

# Fixed observatory locations (degrees, meters)
# Heights assumed to use the same vertical datum.

AMOS_LAT = 20.707403
AMOS_LON = -156.256146
AMOS_ELEV_M = 3086.000

ATLAS_LAT = 20.707553
ATLAS_LON = -156.257010
ATLAS_ELEV_M = 3062.658

def fixed_baseline_enu_km(amos_lat=AMOS_LAT, amos_lon=AMOS_LON, amos_elev_m=AMOS_ELEV_M):
    """Return source-to-ATLAS baseline in source-local ENU kilometres.

    Source lat/lon are geodetic degrees and height metres; ATLAS coordinates
    are module constants. Convert through WGS84 ECEF and rotate to local axes.
    Heights are assumed to have compatible vertical datums.
    """
    def ecef(lat_deg, lon_deg, h_m):
        """Convert geodetic lat/lon degrees and height metres to WGS84 ECEF metres."""
        lat, lon = math.radians(lat_deg), math.radians(lon_deg)
        a = 6378137.0
        e2 = 6.6943799901413165e-3
        n = a / math.sqrt(1.0 - e2 * math.sin(lat)**2)
        return np.array([(n + h_m) * math.cos(lat) * math.cos(lon),
                         (n + h_m) * math.cos(lat) * math.sin(lon),
                         (n * (1.0 - e2) + h_m) * math.sin(lat)])
    xyz = (ecef(ATLAS_LAT, ATLAS_LON, ATLAS_ELEV_M) -
           ecef(amos_lat, amos_lon, amos_elev_m)) / 1000.0
    lat, lon = math.radians(amos_lat), math.radians(amos_lon)
    east = [-math.sin(lon), math.cos(lon), 0.0]
    north = [-math.sin(lat)*math.cos(lon), -math.sin(lat)*math.sin(lon), math.cos(lat)]
    up = [math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat)]
    return np.array([np.dot(xyz, east), np.dot(xyz, north), np.dot(xyz, up)])


def unit(v):
    """Normalize a finite nonzero vector; raise ValueError for degenerate input."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n == 0:
        raise ValueError("Cannot normalize zero/non-finite vector")
    return v / n


def baseline_to_enu_km(horizontal_m, bearing_deg, delta_up_m=0.0):
    """Return source-to-second-site ENU baseline in km.

    horizontal_m and delta_up_m are metres; bearing_deg is clockwise from
    north. A positive vertical component points upward at the source site.
    """
    h = float(horizontal_m) / 1000.0
    b = math.radians(float(bearing_deg))
    return np.array([h * math.sin(b), h * math.cos(b), float(delta_up_m) / 1000.0])


def los_from_az_alt(az_deg, alt_deg):
    """Return an ENU unit LOS for north-clockwise azimuth/altitude in degrees."""
    az = math.radians(float(az_deg)); alt = math.radians(float(alt_deg))
    return np.array([math.cos(alt)*math.sin(az),
                     math.cos(alt)*math.cos(az),
                     math.sin(alt)], dtype=float)


def tangent_basis_az_alt(az_deg, alt_deg):
    """Orthonormal tangent basis (increasing azimuth, increasing altitude)."""
    az = math.radians(float(az_deg)); alt = math.radians(float(alt_deg))
    e_az = unit([math.cos(az), -math.sin(az), 0.0])
    e_alt = unit([-math.sin(alt)*math.sin(az),
                  -math.sin(alt)*math.cos(az),
                   math.cos(alt)])
    return e_az, e_alt


def tangent_offsets_exact(u_ref, u_other, e1, e2):
    """Return signed angular tangent-axis offsets in radians about u_ref.

    Unit directions and orthonormal tangent axes e1/e2 define atan2(numerator,
    u_other dot u_ref) for each component. These are angles, not unscaled
    gnomonic coordinates; at small separation they are ordinary sky offsets.
    """
    den = float(np.dot(u_other, u_ref))
    x = math.atan2(float(np.dot(u_other, e1)), den)
    y = math.atan2(float(np.dot(u_other, e2)), den)
    return x, y


def exact_parallax(b_enu_km, u1, range1_km, e_az, e_alt):
    """Return second-site unit LOS, range km and angular offsets/separation radians.

    b_enu_km points from source to second site; u1 is source LOS and range1_km
    the supplied slant range. e_az/e_alt define the source tangent axes.
    This changes viewpoint of one fixed point, rather than solving its range.
    """
    p = float(range1_km) * u1                 # meteor point relative to station 1
    r2 = p - b_enu_km                         # meteor point relative to station 2
    range2 = float(np.linalg.norm(r2))
    u2 = unit(r2)
    daz, dalt = tangent_offsets_exact(u1, u2, e_az, e_alt)
    sep = math.acos(float(np.clip(np.dot(u1, u2), -1.0, 1.0)))
    return u2, range2, daz, dalt, sep


def small_angle_parallax(b_enu_km, u1, range1_km, e_az, e_alt):
    """Return first-order az-like/alt/total offsets in radians using -b_perp/R.

    Baseline and source slant range use km; tangent vectors are unitless.
    This approximation is compared with exact_parallax, not used to infer a
    new independently measured meteor distance.
    """
    bperp = b_enu_km - np.dot(b_enu_km, u1) * u1
    du = -bperp / float(range1_km)
    return float(np.dot(du, e_az)), float(np.dot(du, e_alt)), float(np.linalg.norm(du))


def local_trail_vectors(u_arr, eaz_arr, ealt_arr, coord=None):
    """Return local unit tangent and +90-degree perpendicular in (az-like,alt).

    Project np.gradient of neighbouring ENU LOS vectors onto their tangent
    bases. If coord is finite with nonzero adjacent spacings, use those
    spacings; otherwise use row index. Callers should supply ordered times.
    Degenerate derivatives yield NaNs. Tangent sign follows supplied order,
    not necessarily a separately established physical motion direction.
    """
    if len(u_arr) < 2:
        return np.full((len(u_arr),2), np.nan), np.full((len(u_arr),2), np.nan)
    if coord is None or len(np.unique(coord[np.isfinite(coord)])) < 2:
        du = np.gradient(u_arr, axis=0)
    else:
        # np.gradient requires usable spacing; fall back if duplicated/nonmonotonic.
        c = np.asarray(coord, dtype=float)
        if np.all(np.isfinite(c)) and np.all(np.diff(c) != 0):
            du = np.gradient(u_arr, c, axis=0)
        else:
            du = np.gradient(u_arr, axis=0)
    tang = []
    perp = []
    for d, ea, el in zip(du, eaz_arr, ealt_arr):
        v = np.array([np.dot(d, ea), np.dot(d, el)], dtype=float)
        n = np.linalg.norm(v)
        if not np.isfinite(n) or n == 0:
            tang.append([np.nan, np.nan]); perp.append([np.nan, np.nan])
        else:
            t = v/n
            tang.append(t)
            # +90 deg in (az-like, alt) tangent coordinates
            perp.append(np.array([-t[1], t[0]]))
    return np.asarray(tang), np.asarray(perp)


def parse_args():
    """Parse trajectory, station, source XML, azimuth convention and output options."""
    p = argparse.ArgumentParser(description="Compute exact and first-order meteor parallax for a two-station baseline.")
    p.add_argument("tsv", help="Trajectory/master TSV containing station, azi[deg], alt[deg], st.dist[km]")
    p.add_argument("-o", "--output", help="Output CSV (default: <tsv>_parallax.csv)")
    p.add_argument("--station", type=int, default=1, help="AMOS station ID in the TSV (default: 1)")
    p.add_argument("--tsv-azimuth-zero", choices=("south", "north"), default="south",
                   help="Azimuth zero convention of TSV azi[deg] (default: south)")
    p.add_argument("--source-xml", help="Use verified AMOS XML station coordinates instead of the default HK site")
    p.add_argument("--xml-tolerance-arcsec",type=float,default=1.,help="XML/TSV matching tolerance in arcsec")
    return p.parse_args()


def main():
    """Write exact/first-order parallax and along/cross diagnostics for the selected station."""
    a = parse_args()
    path = Path(a.tsv)
    outpath = Path(a.output) if a.output else path.with_name(path.stem + "_parallax.csv")
    df = pd.read_csv(path, sep="\t")
    required = ["station", "azi[deg]", "alt[deg]", "st.dist[km]"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required columns: {missing}")
    d = df[df["station"] == a.station].copy().reset_index(drop=True)
    if d.empty:
        raise RuntimeError(f"No rows found with station == {a.station}")

    if a.source_xml:
        import xml.etree.ElementTree as ET
        from select_amos_station import select_xml
        xml_root=ET.parse(a.source_xml).getroot()
        if select_xml(df,xml_root,a.xml_tolerance_arcsec)!=a.station:
            raise ValueError('Selected TSV station does not match source XML')
        amos_lat,amos_lon,amos_height=[float(xml_root.get(k)) for k in ('lat','lng','alt')]
        if not np.isfinite([amos_lat,amos_lon,amos_height]).all() or abs(amos_lat)>90 or abs(amos_lon)>180:
            raise ValueError('Invalid AMOS XML observatory coordinates')
        b=fixed_baseline_enu_km(amos_lat,amos_lon,amos_height)
        print('AMOS geometry from XML:',amos_lat,amos_lon,amos_height)
    else:
        b = fixed_baseline_enu_km()
    baseline_m = math.hypot(b[0], b[1]) * 1000.0
    bearing_deg = math.degrees(math.atan2(b[0], b[1])) % 360.0
    delta_up_m = b[2] * 1000.0
    baseline_3d_m = np.linalg.norm(b)*1000.0

    u_arr=[]; eaz_arr=[]; ealt_arr=[]
    for _,r in d.iterrows():
        az_input = float(r["azi[deg]"])
        az_north = (az_input + (180.0 if a.tsv_azimuth_zero == "south" else 0.0)) % 360.0
        u = los_from_az_alt(az_north, r["alt[deg]"])
        ea,el = tangent_basis_az_alt(az_north, r["alt[deg]"])
        u_arr.append(u); eaz_arr.append(ea); ealt_arr.append(el)
    u_arr=np.asarray(u_arr); eaz_arr=np.asarray(eaz_arr); ealt_arr=np.asarray(ealt_arr)

    time_col = "time[s]" if "time[s]" in d.columns else None
    coord = pd.to_numeric(d[time_col], errors="coerce").to_numpy() if time_col else None
    trail_t, trail_p = local_trail_vectors(u_arr, eaz_arr, ealt_arr, coord)

    rows=[]
    for i,r in d.iterrows():
        R=float(r["st.dist[km]"]); u1=u_arr[i]; ea=eaz_arr[i]; el=ealt_arr[i]
        u2,R2,x,y,sep = exact_parallax(b,u1,R,ea,el)
        sx,sy,stot = small_angle_parallax(b,u1,R,ea,el)
        vec=np.array([x,y]); t=trail_t[i]; p=trail_p[i]
        along=float(np.dot(vec,t)) if np.all(np.isfinite(t)) else np.nan
        cross=float(np.dot(vec,p)) if np.all(np.isfinite(p)) else np.nan

        # Projected baseline magnitude perpendicular to LOS.  Useful for the
        # familiar theta ~= B_perp/R interpretation.
        bperp=b-np.dot(b,u1)*u1
        bperp_m=float(np.linalg.norm(bperp)*1000.0)

        # First-order range recovered from total parallax (diagnostic).
        range_from_total = (np.linalg.norm(bperp) / sep) if sep > 0 else np.nan

        row={
            "station": int(r["station"]),
            "time_s": r.get("time[s]", np.nan),
            "az_deg": float(r["azi[deg]"]),  # Retain original TSV value for compatibility
            "az_north_deg": (float(r["azi[deg]"]) + (180.0 if a.tsv_azimuth_zero == "south" else 0.0)) % 360.0,
            "alt_deg": float(r["alt[deg]"]),
            "range_station1_km": R,
            "range_station2_km": R2,
            "baseline_horizontal_m": baseline_m,
            "baseline_bearing_deg": bearing_deg,
            "baseline_delta_up_m": delta_up_m,
            "baseline_3d_m": baseline_3d_m,
            "baseline_perp_to_los_m": bperp_m,
            "parallax_azlike_arcsec": x*ARCSEC_PER_RAD,
            "parallax_alt_arcsec": y*ARCSEC_PER_RAD,
            "parallax_total_arcsec": sep*ARCSEC_PER_RAD,
            "parallax_along_trail_arcsec": along*ARCSEC_PER_RAD,
            "parallax_cross_trail_arcsec": cross*ARCSEC_PER_RAD,
            "trail_tangent_azlike": t[0],
            "trail_tangent_alt": t[1],
            "small_angle_azlike_arcsec": sx*ARCSEC_PER_RAD,
            "small_angle_alt_arcsec": sy*ARCSEC_PER_RAD,
            "small_angle_total_arcsec": stot*ARCSEC_PER_RAD,
            "exact_minus_small_total_mas": (sep-stot)*ARCSEC_PER_RAD*1000.0,
            "range_from_total_parallax_km_first_order": range_from_total,
        }
        rows.append(row)

    out=pd.DataFrame(rows)
    out.to_csv(outpath,index=False)
    print(f"Reference station: {a.station}")
    print(f"TSV azimuth zero: {a.tsv_azimuth_zero} (internally north-zero)")
    print(f"Baseline: horizontal={baseline_m:.3f} m, bearing={bearing_deg:.3f} deg, delta_up={delta_up_m:.3f} m")
    print(f"3-D baseline: {baseline_3d_m:.3f} m")
    print(f"Rows: {len(out)}")
    print(f"Saved: {outpath}")
    print("Parallax total [arcsec]:", f"{out.parallax_total_arcsec.min():.3f} .. {out.parallax_total_arcsec.max():.3f}")
    print("Cross-trail [arcsec]:", f"{out.parallax_cross_trail_arcsec.min():.3f} .. {out.parallax_cross_trail_arcsec.max():.3f}")
    print("Max |exact-small| [mas]:", f"{out.exact_minus_small_total_mas.abs().max():.6f}")

if __name__ == "__main__":
    main()
