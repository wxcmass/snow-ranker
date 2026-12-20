"""Rank low-elevation towns by forecast snowfall (NOAA NDFD) and publish a static page."""

import csv
import html
import http.client
import io
import json
import math
import os
import random
import re
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import grib2io
import numpy as np
from scipy.spatial import cKDTree


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

def env_num(name, default, cast=int, lo=None, hi=None):
    """Read a numeric env var; blank/invalid values fall back to the default."""
    raw = (os.environ.get(name) or "").strip()
    try:
        val = cast(raw) if raw else default
    except ValueError:
        print(f"Warning: {name}={raw!r} is not a valid number; using {default}.")
        val = default
    if lo is not None:
        val = max(lo, val)
    if hi is not None:
        val = min(hi, val)
    return val


UA = (os.environ.get("NWS_USER_AGENT") or "").strip() or (
    "LowElevationSnowRanker/3.0 (https://github.com/example/snow-ranker; contact@example.com)"
)
STATE_FILTER = (os.environ.get("STATE_FILTER") or "").strip().upper()
NDFD_SNOW_URL = (os.environ.get("NDFD_SNOW_URL") or "").strip() or (
    "https://tgftp.nws.noaa.gov/SL.us008001/ST.opnl/DF.gr2/DC.ndfd/AR.conus/VP.001-003/ds.snow.bin"
)
ELEV_CACHE_PATH = os.environ.get("ELEV_CACHE_PATH", "").strip() or "elevation_cache.json"
ELEV_BATCH_SIZE = env_num("ELEV_BATCH_SIZE", 100, int, 1, 100)
ELEV_WORKERS = env_num("ELEV_WORKERS", 6, int, 1, 10)
ELEV_TIMEOUT = env_num("ELEV_TIMEOUT", 15.0, float, 1.0)
# Wall-clock budget for the whole elevation phase. When it runs out we publish
# what we have (with a warning) instead of letting the job hit its timeout.
ELEV_BUDGET_SECONDS = env_num("ELEV_BUDGET_SECONDS", 900.0, float, 30.0)
# If an upstream source (GeoNames / NDFD) fails, exit non-zero so the previous
# deployment stays live. Set PUBLISH_ON_FAILURE=1 to publish an error page instead.
PUBLISH_ON_FAILURE = (os.environ.get("PUBLISH_ON_FAILURE") or "").strip().lower() in ("1", "true", "yes")

MIN_SNOW_IN = 0.5
MAX_ELEV_FT = 1500
FORECAST_HOURS = 72
MAX_SNAP_KM = 15.0  # towns farther than this from any grid point are treated as off-grid
EARTH_RADIUS_KM = 6371.0
RETRY_STATUSES = {429, 500, 502, 503, 504}
METERS_TO_FEET = 3.280839895
METERS_TO_INCHES = 39.3700787
MM_TO_INCHES = 1.0 / 25.4
MAX_PLAUSIBLE_SNOW_IN = 300.0  # per message; anything above is a fill/garbage value

# Contiguous US: 48 states plus DC
CONUS = frozenset((
    "AL AZ AR CA CO CT DE DC FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
    "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
).split())


class BudgetExceeded(Exception):
    """Raised inside workers when the elevation time budget has run out."""


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #

def fetch_bytes(url, headers, timeout=60, retries=3):
    """Fetch binary data with exponential backoff (honours Retry-After)."""
    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code not in RETRY_STATUSES or attempt >= retries:
                raise
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after and retry_after.strip().isdigit():
                delay = min(60.0, float(retry_after))
            elif e.code == 429:
                # Rate limits are usually per-minute windows; back off harder.
                delay = min(60.0, 5.0 * (2 ** attempt))
            else:
                delay = min(20.0, 1.0 * (2 ** attempt))
        except (OSError, http.client.HTTPException) as e:
            # URLError, TimeoutError, ConnectionResetError, IncompleteRead, ...
            last_err = e
            if attempt >= retries:
                raise
            delay = min(20.0, 1.0 * (2 ** attempt))
        time.sleep(delay + random.uniform(0, 0.5))
    raise last_err  # pragma: no cover


def fetch_json(url, headers, timeout=ELEV_TIMEOUT, retries=2):
    return json.loads(fetch_bytes(url, headers=headers, timeout=timeout, retries=retries))


def coord_key(lat, lon):
    return f"{lat:.4f},{lon:.4f}"


# --------------------------------------------------------------------------- #
# Elevation cache + lookups
# --------------------------------------------------------------------------- #

def load_elev_cache(path):
    """Load {key: elevation_ft}; silently drops malformed entries."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Warning: could not read {path}: {e}")
        return {}
    if not isinstance(data, dict):
        return {}
    clean = {}
    for k, v in data.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            clean[str(k)] = float(v)
    return clean


_cache_flag_written = False


def save_elev_cache(path, cache):
    """Atomic save. Also tells GitHub Actions the cache changed (once)."""
    global _cache_flag_written
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, sort_keys=True, separators=(",", ":"))
        os.replace(tmp_path, path)
    except Exception as e:
        print(f"Warning: could not save {path}: {e}")
        return
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out and not _cache_flag_written:
        try:
            with open(gh_out, "a", encoding="utf-8") as f:
                f.write("cache_changed=true\n")
            _cache_flag_written = True
        except OSError:
            pass


def fetch_open_meteo_batch(batch, headers, timeout=ELEV_TIMEOUT):
    """
    batch: list of (key, lat, lon), up to 100 entries.
    Returns {key: elev_ft or None}.
    """
    lats = ",".join(f"{lat:.4f}" for _, lat, _ in batch)
    lons = ",".join(f"{lon:.4f}" for _, _, lon in batch)
    url = f"https://api.open-meteo.com/v1/elevation?latitude={lats}&longitude={lons}"
    data = fetch_json(url, headers=headers, timeout=timeout, retries=3)
    elevs = data.get("elevation")
    if not isinstance(elevs, list) or len(elevs) != len(batch):
        got = len(elevs) if isinstance(elevs, list) else type(elevs).__name__
        raise ValueError(f"Unexpected Open-Meteo response: got {got}, expected {len(batch)}")
    out = {}
    for (key, _, _), val in zip(batch, elevs):
        out[key] = None
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval) and fval > -500:
            out[key] = round(fval * METERS_TO_FEET, 1)
    return out


def fetch_single_fallback(lat, lon, api_headers):
    """Single-point elevation: USGS EPQS first, then the NWS gridpoint. Returns feet or None."""
    try:
        epqs_url = (
            "https://epqs.nationalmap.gov/v1/json"
            f"?x={lon:.4f}&y={lat:.4f}&units=Feet&wkid=4326&includeDate=false"
        )
        data = fetch_json(epqs_url, headers={"User-Agent": UA}, timeout=10, retries=1)
        val = data.get("value")
        if val is not None:
            fval = float(val)
            if math.isfinite(fval) and fval > -1000:
                return round(fval, 1)
    except Exception:
        pass

    pt = fetch_json(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}", api_headers, timeout=10, retries=1)
    gd = fetch_json(pt["properties"]["forecastGridData"], api_headers, timeout=10, retries=1)
    elev_m = ((gd.get("properties") or {}).get("elevation") or {}).get("value")
    if elev_m is not None and math.isfinite(float(elev_m)):
        return round(float(elev_m) * METERS_TO_FEET, 1)
    return None


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def resolve_elevations(missing, cache, api_headers, deadline):
    """
    Look up elevations for `missing` ({key: (lat, lon)}) and store them in `cache`.
    Returns (n_resolved, budget_hit). Keys that stay out of `cache` are unresolved.
    """
    if not missing:
        return 0, False

    items = [(key, lat, lon) for key, (lat, lon) in missing.items()]
    resolved = 0
    unsaved = 0
    budget_hit = False
    fallback = []
    t0 = time.monotonic()

    def check_budget():
        if time.monotonic() >= deadline:
            raise BudgetExceeded()

    def run_batch(batch):
        check_budget()
        return fetch_open_meteo_batch(batch, {"User-Agent": UA})

    def run_single(item):
        check_budget()
        return fetch_single_fallback(item[1], item[2], api_headers)

    # Phase 1: batched Open-Meteo lookups
    batches = list(chunked(items, ELEV_BATCH_SIZE))
    try:
        with ThreadPoolExecutor(max_workers=ELEV_WORKERS) as pool:
            futs = {pool.submit(run_batch, b): b for b in batches}
            for n, fut in enumerate(as_completed(futs), 1):
                batch = futs[fut]
                try:
                    res = fut.result()
                except BudgetExceeded:
                    budget_hit = True
                    continue
                except Exception as e:
                    print(f"Batch {n}/{len(batches)} failed ({e}); {len(batch)} towns queued for fallback.")
                    fallback.extend(batch)
                    continue
                for key, lat, lon in batch:
                    val = res.get(key)
                    if val is None:
                        fallback.append((key, lat, lon))
                    else:
                        cache[key] = val
                        resolved += 1
                        unsaved += 1
                if n % 5 == 0 or n == len(batches):
                    print(
                        f"Batch elevation progress: {n}/{len(batches)} "
                        f"({time.monotonic() - t0:.0f}s, {len(fallback)} queued for fallback)"
                    )
                    if unsaved:
                        save_elev_cache(ELEV_CACHE_PATH, cache)
                        unsaved = 0
    finally:
        if unsaved:
            save_elev_cache(ELEV_CACHE_PATH, cache)
            unsaved = 0

    # Phase 2: single-point fallback for anything the batch API missed
    if fallback and not budget_hit:
        workers = min(ELEV_WORKERS, 4)  # NWS/USGS are rate limited; stay polite
        print(f"Running USGS/NWS fallback for {len(fallback)} towns (workers={workers})...")
        errors = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(run_single, it): it for it in fallback}
                for n, fut in enumerate(as_completed(futs), 1):
                    key = futs[fut][0]
                    try:
                        val = fut.result()
                    except BudgetExceeded:
                        budget_hit = True
                        continue
                    except Exception as e:
                        errors += 1
                        if errors <= 10:
                            print(f"Elev skip ({key}): {e}")
                        continue
                    if val is not None:
                        cache[key] = val
                        resolved += 1
                        unsaved += 1
                    if n % 50 == 0 or n == len(fallback):
                        print(f"Fallback progress: {n}/{len(fallback)}")
                        if unsaved:
                            save_elev_cache(ELEV_CACHE_PATH, cache)
                            unsaved = 0
        finally:
            if unsaved:
                save_elev_cache(ELEV_CACHE_PATH, cache)
    elif fallback:
        budget_hit = True

    return resolved, budget_hit


# --------------------------------------------------------------------------- #
# Places (GeoNames) and forecast grid (NDFD)
# --------------------------------------------------------------------------- #

def load_places(state_filter):
    """Return [(zip, name, state, lat, lon)] for CONUS, one entry per ZIP."""
    url = "https://download.geonames.org/export/zip/US.zip"
    raw_zip = fetch_bytes(url, headers={"User-Agent": UA}, timeout=60, retries=3)
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        text = zf.read("US.txt").decode("utf-8")
    # QUOTE_NONE: this is a plain TSV; a stray double quote in a place name must not
    # swallow the following tabs/lines.
    reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t", quoting=csv.QUOTE_NONE)
    places = []
    seen = set()
    for r in reader:
        if len(r) < 11 or r[4] not in CONUS:
            continue
        if state_filter and r[4] != state_filter:
            continue
        postal = r[1].strip()
        if not postal or postal in seen:
            continue
        try:
            lat, lon = float(r[9]), float(r[10])
        except ValueError:
            continue
        if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        seen.add(postal)
        places.append((postal, r[2].strip(), r[4], lat, lon))
    print(f"Loaded {len(places)} CONUS ZIP/town records from GeoNames.")
    return places


def strip_wmo_superheaders(raw_bytes):
    """
    NDFD GRIB2 files from TGFTP wrap bulletins with WMO headers. Walk the file and keep
    each complete GRIB2 message (length from Section 0, bytes 8..15, verified by '7777').
    """
    out = bytearray()
    pos = 0
    n = len(raw_bytes)
    while pos < n:
        idx = raw_bytes.find(b"GRIB", pos)
        if idx == -1 or idx + 16 > n:
            break
        if raw_bytes[idx + 7] != 2:
            pos = idx + 4
            continue
        msg_len = struct.unpack(">Q", raw_bytes[idx + 8:idx + 16])[0]
        end = idx + msg_len
        if msg_len >= 16 and end <= n and raw_bytes[end - 4:end] == b"7777":
            out.extend(raw_bytes[idx:end])
            pos = end
        else:
            pos = idx + 4
    return bytes(out) if out else raw_bytes


def _utc(dt):
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _duration_hours(d):
    """grib2io exposes `duration` as a timedelta; tolerate plain numbers and None."""
    if d is None:
        return 0.0
    if isinstance(d, timedelta):
        return d.total_seconds() / 3600.0
    try:
        return float(d)
    except (TypeError, ValueError):
        return 0.0


def _units_to_inches(units):
    u = (units or "").strip().lower()
    if u in ("mm", "millimeter", "millimeters", "kg m-2", "kg/m2", "kg m**-2"):
        return MM_TO_INCHES
    if u in ("in", "inch", "inches"):
        return 1.0
    return METERS_TO_INCHES  # NDFD snow amount is metres


def load_ndfd_snow_grid(grib_path, window_start, window_end):
    """
    Sum NDFD snowfall messages over [window_start, window_end], pro-rating messages that
    only partly overlap the window.

    Returns (lats, lons, total_snow_in, info) where info has 'messages', 'base_time'
    and 'coverage_end'.
    """
    lats = lons = total_in = None
    used = 0
    base_time = None
    coverage_end = None

    with grib2io.open(grib_path) as g:
        for msg in g:
            # Time handling first: skip messages outside the window before decoding data.
            end_dt = getattr(msg, "validDate", None)
            if end_dt is None:
                raise ValueError("GRIB2 message has no valid time; cannot apply forecast window.")
            end_dt = _utc(end_dt)
            dur_h = _duration_hours(getattr(msg, "duration", None))

            if dur_h > 0:
                start_dt = end_dt - timedelta(hours=dur_h)
                overlap = (min(end_dt, window_end) - max(start_dt, window_start)).total_seconds()
                if overlap <= 0:
                    continue
                frac = min(1.0, overlap / (end_dt - start_dt).total_seconds())
            else:
                # Instantaneous message: in or out.
                if not (window_start <= end_dt <= window_end):
                    continue
                frac = 1.0

            raw = msg.data  # property re-decodes if released; read it exactly once
            if np.ma.isMaskedArray(raw):
                raw = raw.filled(np.nan)
            data = np.asarray(raw, dtype=np.float64)

            if lats is None:
                lats, lons = msg.latlons()
                lats = np.asarray(lats, dtype=np.float64)
                lons = np.asarray(lons, dtype=np.float64)
                lons = np.where(lons > 180.0, lons - 360.0, lons)
                total_in = np.zeros(lats.shape, dtype=np.float64)
                try:
                    base_time = _utc(msg.refDate)
                except Exception:
                    base_time = None
            if data.shape != total_in.shape:
                raise ValueError(f"Snow grid shape {data.shape} does not match lat/lon grid {total_in.shape}.")

            inches = np.where(np.isfinite(data) & (data >= 0), data, 0.0) * _units_to_inches(getattr(msg, "units", ""))
            inches[inches > MAX_PLAUSIBLE_SNOW_IN] = 0.0  # fill values / garbage
            total_in += inches * frac
            used += 1
            if coverage_end is None or end_dt > coverage_end:
                coverage_end = end_dt

    if used == 0 or total_in is None:
        raise ValueError("No NDFD snowfall messages overlap the forecast window.")
    print(f"Loaded {used} NDFD snowfall GRIB2 messages.")
    return lats, lons, total_in, {"messages": used, "base_time": base_time, "coverage_end": coverage_end}


def _to_xyz(lat_deg, lon_deg):
    la = np.radians(lat_deg)
    lo = np.radians(lon_deg)
    c = np.cos(la)
    return np.column_stack((c * np.cos(lo), c * np.sin(lo), np.sin(la)))


def snow_at_places(places, lats, lons, snow_grid):
    """
    Nearest-grid-point snowfall for every place, using a KD-tree on the unit sphere
    (vectorised; replaces the per-point Python bucket index).
    Returns (snow_array_in, n_off_grid).
    """
    flat_lat = lats.ravel()
    flat_lon = lons.ravel()
    flat_snow = snow_grid.ravel()
    ok = np.isfinite(flat_lat) & np.isfinite(flat_lon)
    if not ok.all():
        flat_lat, flat_lon, flat_snow = flat_lat[ok], flat_lon[ok], flat_snow[ok]

    tree = cKDTree(_to_xyz(flat_lat, flat_lon))
    town_lat = np.array([p[3] for p in places], dtype=np.float64)
    town_lon = np.array([p[4] for p in places], dtype=np.float64)
    max_chord = MAX_SNAP_KM / EARTH_RADIUS_KM  # chord ~ arc for small distances
    dist, idx = tree.query(_to_xyz(town_lat, town_lon), k=1, distance_upper_bound=max_chord, workers=-1)

    off_grid = ~np.isfinite(dist)  # missing neighbours come back as inf / idx == n
    safe_idx = np.where(off_grid, 0, idx)
    snow = np.where(off_grid, 0.0, flat_snow[safe_idx])
    return snow, int(off_grid.sum())


# --------------------------------------------------------------------------- #
# Page rendering
# --------------------------------------------------------------------------- #

def render_page(template, values):
    """Single-pass placeholder substitution so inserted data is never re-scanned."""
    # Tokens are UPPER_SNAKE words; the pattern stops at a double underscore so adjacent
    # placeholders (e.g. __A____B__) are not merged into one token.
    return re.sub(
        r"__([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*)__",
        lambda m: values.get(m.group(1), m.group(0)),
        template,
    )


def fmt_utc(dt):
    return dt.strftime("%b %d, %Y %H:%M UTC")


def write_step_summary(lines):
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError:
        pass


def main():
    if STATE_FILTER and STATE_FILTER not in CONUS:
        # Fail instead of publishing an empty page over the live site.
        print(f"ERROR: '{STATE_FILTER}' is not a contiguous-US state code or DC.")
        sys.exit(2)

    now_utc = datetime.now(timezone.utc)
    window_end = now_utc + timedelta(hours=FORECAST_HOURS)
    api_headers = {"User-Agent": UA, "Accept": "application/geo+json"}
    warnings = []
    geonames_failed = False
    ndfd_failed = False
    grid_info = {}
    off_grid = 0
    unresolved = 0
    budget_hit = False
    rows = []

    # 1. GeoNames ZIP/town list
    try:
        places = load_places(STATE_FILTER)
        if not places:
            raise ValueError("GeoNames returned no matching places.")
    except Exception as e:
        print("GeoNames error:", e)
        warnings.append(f"Could not load GeoNames ZIP dataset ({e}).")
        geonames_failed = True
        places = []

    # 2. NDFD snowfall grid
    lats = lons = snow_grid = None
    if places:
        tmp_path = None
        try:
            print(f"Downloading NDFD GRIB2: {NDFD_SNOW_URL}")
            raw_grib = fetch_bytes(NDFD_SNOW_URL, headers={"User-Agent": UA}, timeout=90, retries=3)
            clean_grib = strip_wmo_superheaders(raw_grib)
            with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
                tf.write(clean_grib)
                tmp_path = tf.name
            lats, lons, snow_grid, grid_info = load_ndfd_snow_grid(tmp_path, now_utc, window_end)
        except Exception as e:
            print("NDFD GRIB2 error:", e)
            warnings.append(f"Could not load NDFD GRIB2 snowfall dataset ({e}).")
            ndfd_failed = True
            snow_grid = None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    if (geonames_failed or ndfd_failed) and not PUBLISH_ON_FAILURE:
        print("Upstream data failed; exiting non-zero so the previous deployment stays live.")
        write_step_summary(["### Build failed", *[f"- {w}" for w in warnings]])
        sys.exit(1)

    # 3. Snow at every town (vectorised), keep those >= MIN_SNOW_IN
    candidates = []
    if snow_grid is not None:
        snow_vals, off_grid = snow_at_places(places, lats, lons, snow_grid)
        for (postal, name, state, lat, lon), snow_in in zip(places, snow_vals):
            if snow_in >= MIN_SNOW_IN:
                candidates.append((float(snow_in), postal, name, state, lat, lon))
        print(f"Found {len(candidates)} towns with >= {MIN_SNOW_IN} in forecast snow (before elevation filter).")
        if off_grid:
            print(f"{off_grid} towns were farther than {MAX_SNAP_KM:.0f} km from the grid and ignored.")

    # 4. Elevations: persistent cache first, then network for whatever is missing
    elev_cache = load_elev_cache(ELEV_CACHE_PATH)
    cache_size_before = len(elev_cache)
    missing = {}
    for _, _, _, _, lat, lon in candidates:
        key = coord_key(lat, lon)
        if key not in elev_cache and key not in missing:
            missing[key] = (lat, lon)
    print(
        f"Elevation cache hits: {len({coord_key(c[4], c[5]) for c in candidates}) - len(missing)}; "
        f"looking up {len(missing)} new coordinates "
        f"(batch={ELEV_BATCH_SIZE}, workers={ELEV_WORKERS}, budget={ELEV_BUDGET_SECONDS:.0f}s)..."
    )
    if missing:
        deadline = time.monotonic() + ELEV_BUDGET_SECONDS
        _, budget_hit = resolve_elevations(missing, elev_cache, api_headers, deadline)

    # Make sure the cache file exists so the Actions cache-save step never trips on a missing path.
    if not os.path.exists(ELEV_CACHE_PATH):
        save_elev_cache(ELEV_CACHE_PATH, elev_cache)
    print(
        f"Elevation cache: {ELEV_CACHE_PATH} "
        f"({len(elev_cache)} coordinates, {len(elev_cache) - cache_size_before} new)."
    )

    # 5. Assemble rows from the cache (single place where the elevation filter is applied)
    for snow_in, postal, name, state, lat, lon in candidates:
        elev = elev_cache.get(coord_key(lat, lon))
        if elev is None:
            unresolved += 1
            continue
        if round(elev) < MAX_ELEV_FT:
            rows.append((round(snow_in, 2), postal, name, state, round(elev), lat, lon))

    if unresolved:
        warnings.append(
            f"{unresolved} location{'s' if unresolved != 1 else ''} could not be checked for elevation "
            f"and {'were' if unresolved != 1 else 'was'} left out"
            + (" (time budget reached; they will be retried next run)." if budget_hit else ".")
        )

    # Deterministic ordering: most snow first, then lowest elevation, then name.
    rows.sort(key=lambda r: (-r[0], r[4], r[3], r[2], r[1]))

    states_in_rows = sorted({r[3] for r in rows})
    state_options = '<option value="">All states</option>' + "".join(
        f'<option value="{html.escape(st)}">{html.escape(st)}</option>' for st in states_in_rows
    )

    trs = []
    for i, (s, z, n, st, e, lat, lon) in enumerate(rows, 1):
        link = html.escape(f"https://forecast.weather.gov/MapClick.php?lat={lat:.4f}&lon={lon:.4f}")
        n_e, st_e, z_e = html.escape(n), html.escape(st), html.escape(z)
        search = html.escape(f"{n} {st} {z}".lower())
        trs.append(
            f'<tr data-s="{search}" data-st="{st_e}" data-e="{e}" data-n="{n_e}">'
            f'<td class="rank">{i}</td>'
            f'<td class="num" data-v="{s}">{s:.1f} in</td>'
            f'<td data-v="{z_e}">{z_e}</td>'
            f'<td data-v="{html.escape(n.lower())}"><a class="place" href="{link}" target="_blank" rel="noopener">{n_e}, {st_e}</a></td>'
            f'<td class="num" data-v="{e}">{e:,} ft</td>'
            f'</tr>'
        )

    if geonames_failed or ndfd_failed:
        empty_msg = "Data could not be fully loaded right now due to upstream request failures. Try again later."
    else:
        empty_msg = (
            f"No low-elevation locations have {MIN_SNOW_IN} in or more of forecast snow "
            f"in the next {FORECAST_HOURS} hrs. Check back after the next update."
        )
    body = "\n".join(trs) or f'<tr data-s=""><td colspan="5" class="empty">{html.escape(empty_msg)}</td></tr>'

    banner_html = ""
    if warnings:
        banner_html = '<div class="notice" role="status">WARNING: ' + html.escape(" ".join(warnings)) + "</div>"

    scope_label = STATE_FILTER or "Contiguous US"
    window_label = f"Next {FORECAST_HOURS} hrs"
    meta_extra = ""
    if grid_info.get("base_time"):
        meta_extra += f" | Forecast base: {fmt_utc(grid_info['base_time'])}"
    if grid_info.get("coverage_end"):
        meta_extra += f" | Data through: {fmt_utc(grid_info['coverage_end'])}"

    if rows:
        best = rows[0]
        stats_html = (
            f"Locations: <b>{len(rows)}</b> | "
            f"Top: <b>{best[0]:.1f} in</b> | "
            f"Leader: <b>{html.escape(best[2])}, {html.escape(best[3])}</b> | "
            f"States: <b>{len(states_in_rows)}</b>"
        )
    else:
        stats_html = "Locations: <b>0</b> | Top: <b>-</b> | Leader: <b>-</b> | States: <b>0</b>"

    elev_thresholds = [t for t in (1500, 1000, 500) if t <= MAX_ELEV_FT]
    elev_buttons = "".join(
        f'<button type="button" class="btn elev-btn{" active" if i == 0 else ""}" '
        f'data-max="{t}" aria-pressed="{"true" if i == 0 else "false"}">Under {t:,} ft</button>'
        for i, t in enumerate(elev_thresholds)
    )
    elev_toggles = f'<div class="elev-group" role="group" aria-label="Max elevation">{elev_buttons}</div>' if elev_buttons else ""

    page = render_page(TEMPLATE, {
        "ROWS": body,
        "STATS": stats_html,
        "BANNER": banner_html,
        "STATE_OPTIONS": state_options,
        "TOTAL": str(len(rows)),
        "WINDOW": window_label,
        "SCOPE": html.escape(scope_label),
        "UPDATED": fmt_utc(now_utc),
        "META_EXTRA": html.escape(meta_extra),
        "MAXELEV": f"{MAX_ELEV_FT:,}",
        "MINSNOW": f"{MIN_SNOW_IN:g}",
        "ELEV_TOGGLES": elev_toggles,
    })

    os.makedirs("public", exist_ok=True)
    out_path = os.path.join("public", "index.html")
    tmp_out = out_path + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        f.write(page)
    os.replace(tmp_out, out_path)
    print(f"Wrote {out_path} with {len(rows)} rows ({scope_label}, {window_label})")

    write_step_summary([
        "### Low-elevation snow build",
        f"- Scope: **{scope_label}**, window: **{window_label}**",
        f"- Towns with >= {MIN_SNOW_IN} in: **{len(candidates)}**, shown (< {MAX_ELEV_FT:,} ft): **{len(rows)}**",
        f"- Elevation cache: **{len(elev_cache)}** coordinates ({len(elev_cache) - cache_size_before} new)",
        *[f"- WARNING: {w}" for w in warnings],
    ])


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Low-Elevation Snow Ranker</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%23111'/%3E%3Cg stroke='%23fff' stroke-width='2.2' stroke-linecap='round'%3E%3Cpath d='M16 5v22M6.47 10.5l19.06 11M25.53 10.5l-19.06 11'/%3E%3Cpath d='M13.5 8l2.5 2.5L18.5 8M13.5 24l2.5-2.5 2.5 2.5M7.5 14l3-.5-1-2.8M24.5 18l-3 .5 1 2.8M22.5 10.7l-1 2.8 3 .5M9.5 21.3l1-2.8-3-.5'/%3E%3C/g%3E%3C/svg%3E">
<style>
*{box-sizing:border-box}
body{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,"Liberation Mono","Courier New",monospace;font-size:13px;line-height:1.45;background:#fff;color:#111;margin:0;padding:1.25rem}
.wrap{max-width:860px;margin:0 auto}
header{border-bottom:1px solid #111;padding-bottom:.65rem;margin-bottom:.75rem}
h1{font-size:1.15rem;margin:0 0 .25rem;font-weight:700;letter-spacing:-.01em}
.sub{margin:0;color:#444}
.meta{margin:.35rem 0 0;color:#555;font-size:12px}
.notice{border:1px solid #111;padding:.45rem .6rem;margin-bottom:.75rem;background:#f7f7f7}
.stats{border-bottom:1px solid #ccc;padding-bottom:.55rem;margin-bottom:.75rem;color:#333}
.stats b{color:#111}
.toolbar{display:flex;flex-wrap:wrap;gap:.45rem;align-items:center;margin-bottom:.6rem}
.elev-group{display:inline-flex;flex-wrap:wrap}
.elev-group .btn+.btn{margin-left:-1px}
input#q,select#st,button.btn{font-family:inherit;font-size:12px;padding:.3rem .5rem;border:1px solid #999;background:#fff;color:#111;border-radius:0}
input#q{flex:1 1 200px;max-width:260px}
input#q:focus,select#st:focus,button.btn:focus{outline:1px solid #111;border-color:#111;position:relative;z-index:1}
button.btn{cursor:pointer}
button.btn:hover{background:#efefef}
button.btn.active{background:#111;color:#fff;border-color:#111;position:relative;z-index:1}
.subbar{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:.5rem;margin-bottom:.4rem;color:#555;font-size:12px}
.subbar b{color:#111}
.scroll{overflow-x:auto;border-top:1px solid #111;border-bottom:1px solid #111}
table{width:100%;border-collapse:collapse;min-width:520px}
th{text-align:left;padding:.4rem .55rem;border-bottom:1px solid #111;background:#fff;font-weight:700;cursor:pointer;user-select:none;white-space:nowrap}
th:focus-visible{outline:1px solid #111;outline-offset:-3px}
th.nosort{cursor:default}
th.asc:after{content:" ^"}
th.desc:after{content:" v"}
td{padding:.32rem .55rem;border-bottom:1px solid #e2e2e2;vertical-align:top}
tbody tr:last-child td{border-bottom:0}
tbody tr:hover{background:#f5f5f5}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th.num{text-align:right}
.rank{width:3.2rem;text-align:right;color:#555;font-variant-numeric:tabular-nums}
a.place{color:#111;text-decoration:underline}
a.place:hover{background:#111;color:#fff;text-decoration:none}
.empty{text-align:center;color:#555;padding:1.5rem .5rem}
footer{margin-top:.75rem;color:#555;font-size:11px}
</style></head><body>
<div class="wrap">
<header>
<h1>Low-Elevation Snow Ranker</h1>
<p class="sub">US ZIP codes under __MAXELEV__ ft with &gt;= __MINSNOW__ in forecast snow (NOAA NDFD 2.5 km).</p>
<p class="meta">Scope: __SCOPE__ | Window: __WINDOW__ | Updated: __UPDATED____META_EXTRA__</p>
</header>
__BANNER__
<div class="stats">__STATS__</div>
<div class="toolbar">
<input id="q" type="search" placeholder="Filter place, state, ZIP..." aria-label="Filter places">
<select id="st" aria-label="Filter by state">__STATE_OPTIONS__</select>
__ELEV_TOGGLES__
</div>
<div class="subbar">
<span id="count">Showing <b>__TOTAL__</b> of <b>__TOTAL__</b> locations</span>
<button id="csv" type="button" class="btn">Export CSV</button>
</div>
<div class="scroll"><table>
<thead><tr>
<th class="nosort" style="text-align:right">#</th>
<th class="num desc" data-k="1" data-t="n" tabindex="0" aria-sort="descending">Snow</th>
<th data-k="2" data-t="s" tabindex="0" aria-sort="none">ZIP</th>
<th data-k="3" data-t="s" tabindex="0" aria-sort="none">Place</th>
<th class="num" data-k="4" data-t="n" tabindex="0" aria-sort="none">Elev</th>
</tr></thead>
<tbody>
__ROWS__
</tbody></table></div>
<footer>Source: NOAA NDFD 2.5 km CONUS GRIB2. Elevation cached locally per town. Click a place for the NWS forecast.</footer>
</div>
<script>
const tb=document.querySelector('tbody');
const q=document.getElementById('q');
const st=document.getElementById('st');
const elevBtns=[...document.querySelectorAll('.elev-btn')];
const countEl=document.getElementById('count');
const csvBtn=document.getElementById('csv');
const allRows=[...tb.querySelectorAll('tr[data-st]')];
const ths=[...document.querySelectorAll('th[data-k]')];
const activeElev=elevBtns.find(b=>b.classList.contains('active'));
let maxElev=activeElev?+activeElev.dataset.max:Infinity;
let sortK=1,sortAsc=false;

function renum(){
  let shown=0;
  for(const r of allRows){
    if(r.style.display!=='none'){r.cells[0].textContent=++shown;}
  }
  countEl.innerHTML='Showing <b>'+shown+'</b> of <b>'+allRows.length+'</b> locations';
}

function applyFilters(){
  const s=q.value.trim().toLowerCase();
  const stateVal=st.value;
  for(const r of allRows){
    const ok=(!s||(r.dataset.s||'').includes(s))
      &&(!stateVal||r.dataset.st===stateVal)
      &&(+r.dataset.e<maxElev);
    r.style.display=ok?'':'none';
  }
  renum();
}

q.addEventListener('input',applyFilters);
st.addEventListener('change',applyFilters);
elevBtns.forEach(btn=>{
  btn.addEventListener('click',()=>{
    maxElev=+btn.dataset.max;
    elevBtns.forEach(b=>{
      const on=(b===btn);
      b.classList.toggle('active',on);
      b.setAttribute('aria-pressed',String(on));
    });
    applyFilters();
  });
});

function sortBy(th){
  const k=+th.dataset.k,t=th.dataset.t;
  if(k===sortK){sortAsc=!sortAsc;}else{sortK=k;sortAsc=(t==='s');}
  allRows.sort((a,b)=>{
    let x=a.cells[k].dataset.v,y=b.cells[k].dataset.v;
    if(t==='n'){x=+x;y=+y;}
    return (x>y?1:x<y?-1:0)*(sortAsc?1:-1);
  });
  const frag=document.createDocumentFragment();
  allRows.forEach(r=>frag.appendChild(r));
  tb.appendChild(frag);
  ths.forEach(h=>{h.classList.remove('asc','desc');h.setAttribute('aria-sort','none');});
  th.classList.add(sortAsc?'asc':'desc');
  th.setAttribute('aria-sort',sortAsc?'ascending':'descending');
  renum();
}
ths.forEach(th=>{
  th.addEventListener('click',()=>sortBy(th));
  th.addEventListener('keydown',e=>{
    if(e.key==='Enter'||e.key===' '){e.preventDefault();sortBy(th);}
  });
});

csvBtn.addEventListener('click',()=>{
  const lines=['Rank,Snow (in),ZIP,Place,State,Elevation (ft),Forecast URL'];
  // Quote text fields; neutralise leading =,+,-,@ so spreadsheets don't evaluate them.
  const txt=v=>{v=String(v);if(/^[=+\-@\t\r]/.test(v)){v="'"+v;}return '"'+v.replace(/"/g,'""')+'"';};
  allRows.filter(r=>r.style.display!=='none').forEach(r=>{
    const a=r.cells[3].querySelector('a.place');
    lines.push([
      r.cells[0].textContent.trim(),
      r.cells[1].dataset.v,
      txt(r.cells[2].textContent.trim()),
      txt(r.dataset.n||''),
      r.dataset.st||'',
      r.dataset.e||'',
      txt(a?a.href:'')
    ].join(','));
  });
  const blob=new Blob(['\ufeff'+lines.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8;'});
  const url=URL.createObjectURL(blob);
  const link=document.createElement('a');
  link.href=url;
  link.download='low-elevation-snow-rankings.csv';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(()=>URL.revokeObjectURL(url),1000);
});

renum();
</script></body></html>"""


if __name__ == "__main__":
    main()
