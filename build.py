import csv
import html
import io
import json
import os
import struct
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import grib2io
import numpy as np

ua = (os.environ.get("NWS_USER_AGENT") or "").strip() or (
    "LowElevationSnowRanker/3.0 (https://github.com/example/snow-ranker; contact@example.com)"
)
state_filter = (os.environ.get("STATE_FILTER") or "").strip().upper()
NDFD_SNOW_URL = (os.environ.get("NDFD_SNOW_URL") or "").strip() or (
    "https://tgftp.nws.noaa.gov/SL.us008001/ST.opnl/DF.gr2/DC.ndfd/AR.conus/VP.001-003/ds.snow.bin"
)
ELEV_CACHE_PATH = os.environ.get("ELEV_CACHE_PATH", "elevation_cache.json")
ELEV_BATCH_SIZE = max(1, min(100, int(os.environ.get("ELEV_BATCH_SIZE", "100"))))
ELEV_WORKERS = max(1, min(10, int(os.environ.get("ELEV_WORKERS", "6"))))
ELEV_TIMEOUT = float(os.environ.get("ELEV_TIMEOUT", "15"))

MIN_SNOW_IN = 0.5
MAX_ELEV_FT = 1000
FORECAST_HOURS = 72
RETRY_STATUSES = {429, 500, 502, 503, 504}
METERS_TO_FEET = 3.280839895

rows = []
warnings = []
skipped_elev = 0
geonames_failed = False
ndfd_failed = False

# Contiguous US: 48 states plus DC
CONUS = set((
    "AL AZ AR CA CO CT DE DC FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
    "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
).split())

if state_filter and state_filter not in CONUS:
    msg = f"'{state_filter}' is not in the contiguous US; no rows will be produced."
    print(msg)
    warnings.append(msg)


def fetch_bytes(url, headers, timeout=60, retries=3):
    """Fetch binary data with exponential backoff retry."""
    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in RETRY_STATUSES and attempt < retries:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after and retry_after.isdigit():
                    delay = min(30.0, float(retry_after))
                else:
                    delay = min(20.0, 1.0 * (2 ** attempt))
                time.sleep(delay)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(min(20.0, 1.0 * (2 ** attempt)))
                continue
            raise
    raise last_err


def fetch_json(url, headers, timeout=ELEV_TIMEOUT, retries=2):
    """Fetch JSON with retry/backoff."""
    raw = fetch_bytes(url, headers=headers, timeout=timeout, retries=retries)
    return json.loads(raw)


def load_elev_cache(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception as e:
            print(f"Warning: could not read {path}: {e}")
    return {}


def save_elev_cache(path, cache):
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=0, sort_keys=True)
        os.replace(tmp_path, path)
    except Exception as e:
        print(f"Warning: could not save {path}: {e}")


def fetch_open_meteo_batch(items, headers, timeout=ELEV_TIMEOUT):
    """
    Query Open-Meteo Elevation API for up to 100 coordinates in a single HTTP call.
    Returns dict mapping cache_key -> elev_ft (or None if missing).
    """
    lats_param = ",".join(f"{item[4]:.4f}" for item in items)
    lons_param = ",".join(f"{item[5]:.4f}" for item in items)
    url = f"https://api.open-meteo.com/v1/elevation?latitude={lats_param}&longitude={lons_param}"
    data = fetch_json(url, headers=headers, timeout=timeout, retries=2)
    elevs = data.get("elevation")
    if not isinstance(elevs, list) or len(elevs) != len(items):
        raise ValueError(
            f"Unexpected Open-Meteo response length: got {len(elevs) if isinstance(elevs, list) else type(elevs)}, expected {len(items)}"
        )
    out = {}
    for item, val in zip(items, elevs):
        key = f"{item[4]:.4f},{item[5]:.4f}"
        if val is not None:
            try:
                fval = float(val)
                if np.isfinite(fval) and fval > -500:
                    out[key] = round(fval * METERS_TO_FEET, 1)
                    continue
            except (TypeError, ValueError):
                pass
        out[key] = None
    return out


def fetch_single_fallback(lat, lon, headers):
    """
    Fallback single-point elevation lookup: USGS EPQS first, then NWS /points.
    Returns elev_ft (float) or None.
    """
    # Primary fallback: USGS Elevation Point Query Service
    try:
        epqs_url = (
            "https://epqs.nationalmap.gov/v1/json"
            f"?x={lon}&y={lat}&units=Feet&wkid=4326&includeDate=false"
        )
        data = fetch_json(epqs_url, headers={"User-Agent": ua}, timeout=10, retries=1)
        val = data.get("value")
        if val is not None and float(val) > -1000:
            return round(float(val), 1)
    except Exception:
        pass

    # Secondary fallback: NWS /points -> forecastGridData
    pt = fetch_json(f"https://api.weather.gov/points/{lat},{lon}", headers, timeout=10, retries=1)
    grid_url = pt["properties"]["forecastGridData"]
    gd = fetch_json(grid_url, headers, timeout=10, retries=1)
    elev_m = ((gd.get("properties") or {}).get("elevation") or {}).get("value")
    if elev_m is not None:
        return round(float(elev_m) * METERS_TO_FEET, 1)
    return None


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def strip_wmo_superheaders(raw_bytes):
    """
    NDFD GRIB2 files from TGFTP wrap bulletins with WMO flag field separators.
    Read each GRIB2 message's exact byte length from Section 0 (bytes 8..15).
    """
    out = bytearray()
    pos = 0
    n = len(raw_bytes)
    while pos < n:
        idx = raw_bytes.find(b"GRIB", pos)
        if idx == -1 or idx + 16 > n:
            break
        edition = raw_bytes[idx + 7]
        if edition != 2:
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


def load_ndfd_snow_grid(grib_path, window_start, window_end):
    """
    Sum NDFD GRIB2 snowfall messages overlapping [window_start, window_end].
    Returns (lats, lons, total_snow_in) as 2D numpy arrays.
    """
    total_in = None
    lats = lons = None
    msgs_used = 0
    with grib2io.open(grib_path) as g:
        for msg in g:
            data = np.asarray(msg.data, dtype=np.float64)
            if np.ma.isMaskedArray(msg.data):
                data = np.where(msg.data.mask, 0.0, data)
            data = np.where(np.isfinite(data) & (data >= 0), data, 0.0)

            if lats is None:
                lats, lons = msg.latlons()
                lats = np.asarray(lats, dtype=np.float64)
                lons = np.asarray(lons, dtype=np.float64)
                lons = np.where(lons > 180.0, lons - 360.0, lons)
                total_in = np.zeros_like(data, dtype=np.float64)

            frac = 1.0
            try:
                end_dt = getattr(msg, "validDate", None)
                if end_dt is not None:
                    if end_dt.tzinfo is None:
                        end_dt = end_dt.replace(tzinfo=timezone.utc)
                    dur_hrs = float(getattr(msg, "duration", 6) or 6)
                    start_dt = end_dt - timedelta(hours=dur_hrs)
                    if end_dt <= window_start or start_dt >= window_end:
                        continue
                    ov_start = max(start_dt, window_start)
                    ov_end = min(end_dt, window_end)
                    frac = max(0.0, (ov_end - ov_start).total_seconds() / (end_dt - start_dt).total_seconds())
            except Exception:
                frac = 1.0

            units = (getattr(msg, "units", "") or "").strip().lower()
            if units in ("m", "meter", "meters"):
                conv = 39.3700787
            elif units in ("mm", "millimeter", "millimeters"):
                conv = 1.0 / 25.4
            elif units in ("kg m-2", "kg/m2", "kg m**-2"):
                conv = 1.0 / 25.4
            else:
                conv = 39.3700787

            total_in += data * conv * frac
            msgs_used += 1

    print(f"Loaded {msgs_used} NDFD snowfall GRIB2 messages.")
    return lats, lons, total_in


def build_grid_bucket_index(lats, lons, step=0.25):
    """Build a lightweight pure-NumPy/Python spatial bucket index for fast nearest-neighbor lookup."""
    buckets = {}
    ny, nx = lats.shape
    bi = np.floor(lats / step).astype(np.int32)
    bj = np.floor(lons / step).astype(np.int32)
    for y in range(ny):
        for x in range(nx):
            key = (int(bi[y, x]), int(bj[y, x]))
            lst = buckets.get(key)
            if lst is None:
                buckets[key] = [(y, x)]
            else:
                lst.append((y, x))
    return buckets, step


def nearest_snow(lat, lon, lats, lons, snow_grid, buckets, step):
    """Return snowfall (in) at the nearest NDFD grid point to (lat, lon)."""
    ci = int(np.floor(lat / step))
    cj = int(np.floor(lon / step))
    best_d2 = float("inf")
    best_val = 0.0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            pts = buckets.get((ci + di, cj + dj))
            if not pts:
                continue
            for y, x in pts:
                dlat = lats[y, x] - lat
                dlon = (lons[y, x] - lon) * np.cos(np.radians(lat))
                d2 = dlat * dlat + dlon * dlon
                if d2 < best_d2:
                    best_d2 = d2
                    best_val = float(snow_grid[y, x])
    return best_val


def main():
    global rows, warnings, skipped_elev, geonames_failed, ndfd_failed

    now_utc = datetime.now(timezone.utc)
    window_end = now_utc + timedelta(hours=FORECAST_HOURS)
    api_headers = {"User-Agent": ua, "Accept": "application/geo+json"}

    # 1. Download GeoNames US ZIP/town list (1 request)
    try:
        url = "https://download.geonames.org/export/zip/US.zip"
        raw_zip = fetch_bytes(url, headers={"User-Agent": ua}, timeout=20, retries=2)
        zf = zipfile.ZipFile(io.BytesIO(raw_zip))
        txt = zf.read("US.txt").decode("utf-8").splitlines()
        places = [
            (r[1], r[2], r[4], float(r[9]), float(r[10]))
            for r in csv.reader(txt, delimiter="\t")
            if len(r) >= 11 and r[9] and r[10] and r[4] in CONUS
            and (not state_filter or r[4] == state_filter)
        ]
        print(f"Loaded {len(places)} CONUS ZIP/town records from GeoNames.")
    except Exception as e:
        print("GeoNames error:", e)
        warnings.append(f"Could not load GeoNames ZIP dataset ({html.escape(str(e))}).")
        geonames_failed = True
        places = []

    # 2. Download bulk NDFD CONUS snowfall GRIB2 (1 request, no API rate limit)
    lats = lons = snow_grid = None
    if places:
        try:
            print(f"Downloading NDFD GRIB2: {NDFD_SNOW_URL}")
            raw_grib = fetch_bytes(NDFD_SNOW_URL, headers={"User-Agent": ua}, timeout=90, retries=2)
            clean_grib = strip_wmo_superheaders(raw_grib)
            with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
                tf.write(clean_grib)
                tmp_grib_path = tf.name
            try:
                lats, lons, snow_grid = load_ndfd_snow_grid(tmp_grib_path, now_utc, window_end)
            finally:
                if os.path.exists(tmp_grib_path):
                    os.remove(tmp_grib_path)
        except Exception as e:
            print("NDFD GRIB2 error:", e)
            warnings.append(f"Could not load NDFD GRIB2 snowfall dataset ({html.escape(str(e))}).")
            ndfd_failed = True

    # 3. Map every town locally against the GRIB2 grid, filter to >= MIN_SNOW_IN first
    snowy_candidates = []
    if snow_grid is not None and lats is not None and lons is not None:
        buckets, step = build_grid_bucket_index(lats, lons, step=0.25)
        for postal, name, state, lat, lon in places:
            snow_in = nearest_snow(lat, lon, lats, lons, snow_grid, buckets, step)
            if snow_in >= MIN_SNOW_IN:
                snowy_candidates.append((snow_in, postal, name, state, lat, lon))
        print(f"Found {len(snowy_candidates)} towns with >= {MIN_SNOW_IN} in forecast snow (before elevation filter).")

    # 4. Elevation lookup: persistent cache + batched Open-Meteo API + concurrent workers + USGS/NWS fallback
    elev_cache = load_elev_cache(ELEV_CACHE_PATH)
    cache_lock = threading.Lock()
    cache_dirty = False
    to_lookup = []
    key_to_items = {}

    for item in snowy_candidates:
        snow_in, postal, name, state, lat, lon = item
        key = f"{lat:.4f},{lon:.4f}"
        if key in elev_cache:
            elev_ft = elev_cache[key]
            if elev_ft is not None and elev_ft < MAX_ELEV_FT and round(elev_ft) < MAX_ELEV_FT:
                rows.append((round(snow_in, 2), postal, name, state, round(elev_ft), lat, lon))
        else:
            if key not in key_to_items:
                key_to_items[key] = []
                to_lookup.append(item)
            key_to_items[key].append(item)

    hits = len(snowy_candidates) - sum(len(v) for v in key_to_items.values())
    print(
        f"Elevation cache hits: {hits}; fetching {len(to_lookup)} unique new towns "
        f"(batch size={ELEV_BATCH_SIZE}, workers={ELEV_WORKERS})..."
    )

    fallback_items = []

    if to_lookup:
        batches = list(chunked(to_lookup, ELEV_BATCH_SIZE))
        t0 = time.monotonic()
        done_batches = 0
        try:
            with ThreadPoolExecutor(max_workers=ELEV_WORKERS) as pool:
                future_map = {
                    pool.submit(fetch_open_meteo_batch, batch, {"User-Agent": ua}): batch
                    for batch in batches
                }
                for fut in as_completed(future_map):
                    batch = future_map[fut]
                    done_batches += 1
                    try:
                        batch_res = fut.result()
                        with cache_lock:
                            for item in batch:
                                key = f"{item[4]:.4f},{item[5]:.4f}"
                                val = batch_res.get(key)
                                if val is not None:
                                    elev_cache[key] = val
                                    cache_dirty = True
                                    if val < MAX_ELEV_FT and round(val) < MAX_ELEV_FT:
                                        for dup in key_to_items[key]:
                                            s_in, p_code, nm, st, lt, ln = dup
                                            rows.append((round(s_in, 2), p_code, nm, st, round(val), lt, ln))
                                else:
                                    fallback_items.append(item)
                    except Exception as e:
                        print(f"Batch {done_batches}/{len(batches)} failed ({e}); queueing {len(batch)} items for fallback.")
                        fallback_items.extend(batch)

                    if done_batches % 5 == 0 or done_batches == len(batches):
                        elapsed = time.monotonic() - t0
                        print(
                            f"Batch elevation progress: {done_batches}/{len(batches)} "
                            f"({elapsed:.1f}s elapsed, {len(fallback_items)} queued for fallback)"
                        )
                        if cache_dirty:
                            with cache_lock:
                                save_elev_cache(ELEV_CACHE_PATH, elev_cache)
                                cache_dirty = False
        finally:
            if cache_dirty:
                save_elev_cache(ELEV_CACHE_PATH, elev_cache)
                cache_dirty = False

    # 4b. Single-point fallback only for items missed by batch API
    if fallback_items:
        print(f"Running USGS/NWS fallback for {len(fallback_items)} towns (workers={min(ELEV_WORKERS, 8)})...")
        done_fb = 0
        try:
            with ThreadPoolExecutor(max_workers=min(ELEV_WORKERS, 8)) as pool:
                future_map = {
                    pool.submit(fetch_single_fallback, item[4], item[5], api_headers): item
                    for item in fallback_items
                }
                for fut in as_completed(future_map):
                    item = future_map[fut]
                    done_fb += 1
                    key = f"{item[4]:.4f},{item[5]:.4f}"
                    try:
                        elev_ft = fut.result()
                        if elev_ft is not None:
                            with cache_lock:
                                elev_cache[key] = elev_ft
                                cache_dirty = True
                            if elev_ft < MAX_ELEV_FT and round(elev_ft) < MAX_ELEV_FT:
                                for dup in key_to_items[key]:
                                    s_in, p_code, nm, st, lt, ln = dup
                                    rows.append((round(s_in, 2), p_code, nm, st, round(elev_ft), lt, ln))
                        else:
                            skipped_elev += len(key_to_items[key])
                    except Exception as e:
                        print(f"Elev skip ({key}): {e}")
                        skipped_elev += len(key_to_items[key])

                    if done_fb % 50 == 0 or done_fb == len(fallback_items):
                        print(f"Fallback progress: {done_fb}/{len(fallback_items)}")
                        if cache_dirty:
                            with cache_lock:
                                save_elev_cache(ELEV_CACHE_PATH, elev_cache)
                                cache_dirty = False
        finally:
            if cache_dirty:
                save_elev_cache(ELEV_CACHE_PATH, elev_cache)
                cache_dirty = False

    print(f"Elevation cache saved: {ELEV_CACHE_PATH} ({len(elev_cache)} total cached coordinates).")

    if skipped_elev:
        warnings.append(f"{skipped_elev} elevation lookup{'s' if skipped_elev != 1 else ''} failed and were skipped.")

    rows.sort(key=lambda r: r[0], reverse=True)
    top = max([r[0] for r in rows] + [0.01])

    states_in_rows = sorted({r[3] for r in rows})
    state_options = '<option value="">All states</option>' + "".join(
        f'<option value="{html.escape(st)}">{html.escape(st)}</option>' for st in states_in_rows
    )

    trs = []
    for i, (s, z, n, st, e, lat, lon) in enumerate(rows, 1):
        link = html.escape(f"https://forecast.weather.gov/MapClick.php?lat={lat}&lon={lon}")
        w = round(s / top * 100)
        ew = max(3, min(100, round(e / 1000 * 100)))
        search = html.escape(f"{n} {st} {z}".lower())
        trs.append(
            f'<tr data-s="{search}" data-st="{html.escape(st)}" data-e="{e}">'
            f'<td class="rank">{i}</td>'
            f'<td class="num snow" data-v="{s}"><span class="bar" style="width:{w}%"></span><span class="val">{s:.1f}<small>in</small></span></td>'
            f'<td class="zip" data-v="{z}">{z}</td>'
            f'<td data-v="{html.escape(n.lower())}"><a class="place" href="{link}" target="_blank" rel="noopener">{html.escape(n)}</a><span class="pill">{html.escape(st)}</span></td>'
            f'<td class="num elev" data-v="{e}"><span class="ev">{e:,} ft</span><span class="meter"><i style="width:{ew}%"></i></span></td>'
            f'</tr>'
        )

    if geonames_failed or ndfd_failed:
        empty_msg = "Data could not be fully loaded right now due to upstream request failures. Try again later."
    else:
        empty_msg = f"No low-elevation locations have {MIN_SNOW_IN} in or more of forecast snow in the next {FORECAST_HOURS} hrs. Check back after the next update."
    body = "\n".join(trs) or f'<tr data-s=""><td colspan="5" class="empty">{empty_msg}</td></tr>'

    banner_html = ""
    if warnings:
        banner_html = '<div class="notice" role="status">' + " ".join(warnings) + "</div>"

    scope_label = state_filter or "Contiguous US (all towns)"
    updated = now_utc.strftime("%b %d, %Y %H:%M UTC")
    window_label = f"Next {FORECAST_HOURS} hrs"

    if rows:
        best = rows[0]
        stats = [
            (str(len(rows)), "Locations ranked"),
            (f"{best[0]:.1f} in", "Top snowfall"),
            (f"{html.escape(best[2])}, {html.escape(best[3])}", "Snowiest place"),
            (str(len(states_in_rows)), "States covered"),
        ]
    else:
        stats = [("0", "Locations ranked"), ("-", "Top snowfall"), ("-", "Snowiest place"), ("0", "States covered")]
    stats_html = "".join(
        f'<div class="stat"><div class="sv">{v}</div><div class="sl">{l}</div></div>' for v, l in stats
    )

    page = (TEMPLATE
            .replace("__ROWS__", body)
            .replace("__STATS__", stats_html)
            .replace("__BANNER__", banner_html)
            .replace("__STATE_OPTIONS__", state_options)
            .replace("__TOTAL__", str(len(rows)))
            .replace("__WINDOW__", window_label)
            .replace("__SCOPE__", html.escape(scope_label))
            .replace("__UPDATED__", updated))

    os.makedirs("public", exist_ok=True)
    with open("public/index.html", "w", encoding="utf-8") as f:
        f.write(page)
    print(f"Wrote public/index.html with {len(rows)} rows ({scope_label}, {window_label})")


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Low-Elevation Snow Ranker</title>
<style>
:root{--bg:#f5f7fa;--card:#ffffff;--surface:#eef2f7;--text:#0f172a;--muted:#526074;--line:#d5dde8;--accent:#1d4ed8;--accent-hover:#1e40af;--bar:#bfdbfe;--zebra:#f8fafc;--hover:#eff6ff;--pill:#e2e8f0;--pilltext:#1e293b;--hero:#1e3a8a;--meter:#0284c7;--gold:#d97706;--silver:#64748b;--bronze:#b45309;--warn-bg:#fef3c7;--warn-border:#d97706;--warn-text:#78350f}
*{box-sizing:border-box}
body{font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text);margin:0;line-height:1.45}
.hero{background:var(--hero);color:#fff;padding:2.25rem 1rem 4.75rem;border-bottom:4px solid var(--accent)}
.wrap{max-width:980px;margin:0 auto}
.eyebrow{font-size:.75rem;text-transform:uppercase;letter-spacing:.12em;color:#bfdbfe;margin:0 0 .45rem;font-weight:600}
h1{font-size:clamp(1.7rem,4vw,2.4rem);margin:0 0 .45rem;letter-spacing:-.025em;line-height:1.1}
.sub{margin:0;color:#e2e8f0;max-width:600px}
main{max-width:980px;margin:-2.75rem auto 0;padding:0 1rem 2.5rem}
.notice{background:var(--warn-bg);color:var(--warn-text);border:1px solid var(--warn-border);border-left:4px solid var(--warn-border);border-radius:6px;padding:.65rem .9rem;margin-bottom:.9rem;font-size:.86rem}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.75rem;margin-bottom:.9rem}
.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.9rem 1rem}
.sv{font-size:1.3rem;font-weight:700;letter-spacing:-.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sl{font-size:.7rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-top:.15rem}
.panel{background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.toolbar{display:flex;flex-wrap:wrap;gap:.65rem;align-items:center;justify-content:space-between;padding:.8rem 1rem;border-bottom:1px solid var(--line);background:var(--surface)}
.controls{display:flex;flex-wrap:wrap;gap:.5rem;align-items:center;flex:1 1 320px}
.search{position:relative;flex:1 1 200px;max-width:280px}
.search svg{position:absolute;left:.65rem;top:50%;transform:translateY(-50%);width:15px;height:15px;color:var(--muted)}
input#q,select#st{padding:.48rem .65rem;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--text);font-size:.88rem;outline:none}
input#q{width:100%;padding-left:2rem}
input#q:focus,select#st:focus{border-color:var(--accent)}
.btn{padding:.48rem .75rem;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--text);font-size:.84rem;font-weight:600;cursor:pointer;white-space:nowrap}
.btn:hover{background:var(--hover);border-color:var(--accent);color:var(--accent)}
.btn.active{background:var(--accent);border-color:var(--accent);color:#fff}
.meta{color:var(--muted);font-size:.78rem;text-align:right;line-height:1.4}
.meta b{color:var(--text);font-weight:600}
.subbar{display:flex;align-items:center;justify-content:space-between;padding:.45rem 1rem;border-bottom:1px solid var(--line);background:var(--card);font-size:.78rem;color:var(--muted)}
.subbar b{color:var(--text)}
.scroll{overflow:auto;max-height:70vh}
table{width:100%;border-collapse:collapse;min-width:620px}
th{position:sticky;top:0;z-index:2;background:var(--card);text-align:left;padding:.65rem .9rem;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);border-bottom:2px solid var(--line);cursor:pointer;user-select:none;white-space:nowrap}
th:hover{color:var(--text)}
th.nosort{cursor:default}
th.nosort:hover{color:var(--muted)}
th[data-k]:after{content:"";display:inline-block;margin-left:.35rem;border:4px solid transparent;opacity:0}
th.asc:after{border-bottom-color:currentColor;border-top-width:0;opacity:1}
th.desc:after{border-top-color:currentColor;border-bottom-width:0;opacity:1}
td{padding:.6rem .9rem;border-bottom:1px solid var(--line)}
tbody tr:nth-child(even){background:var(--zebra)}
tbody tr:hover{background:var(--hover)}
tbody tr:last-child td{border-bottom:0}
.num{text-align:right;font-variant-numeric:tabular-nums}
th.num{text-align:right}
.rank{width:3.4rem;color:var(--muted);font-weight:600;text-align:center}
.rank.t1,.rank.t2,.rank.t3{color:#fff;font-weight:700}
.rank.t1{background:var(--gold)}
.rank.t2{background:var(--silver)}
.rank.t3{background:var(--bronze)}
.snow{position:relative;min-width:150px}
.snow .bar{position:absolute;left:.5rem;top:22%;bottom:22%;background:var(--bar);border-radius:3px;max-width:calc(100% - 1rem);transition:width .2s ease}
.snow .val{position:relative;font-weight:700;padding-right:.2rem}
.snow small{font-weight:500;color:var(--muted);margin-left:.2rem;font-size:.72rem}
.zip{color:var(--muted);font-variant-numeric:tabular-nums}
a.place{color:var(--text);font-weight:600;text-decoration:none}
a.place:hover{color:var(--accent);text-decoration:underline}
.pill{display:inline-block;margin-left:.45rem;padding:.08rem .45rem;border-radius:4px;background:var(--pill);color:var(--pilltext);font-size:.7rem;font-weight:700;letter-spacing:.03em}
.elev .ev{display:block}
.meter{display:block;height:4px;border-radius:2px;background:var(--line);margin:.3rem 0 0 auto;width:80px;overflow:hidden}
.meter i{display:block;height:100%;background:var(--meter)}
.empty{text-align:center;color:var(--muted);padding:2.5rem 1rem}
footer{color:var(--muted);font-size:.78rem;margin-top:1rem;text-align:center}
@media (max-width:640px){.meta{text-align:left}.hero{padding-bottom:4.25rem}}
</style></head><body>
<header class="hero"><div class="wrap">
<p class="eyebrow">NWS NDFD GRIB2 &middot; contiguous US &middot; __WINDOW__</p>
<h1>Low-Elevation Snow Ranker</h1>
<p class="sub">Contiguous US ZIP codes under 1,000 ft with at least 0.5 in of forecast snow over the next 72 hours, ranked from bulk NOAA NDFD 2.5 km gridded snowfall.</p>
</div></header>
<main>
__BANNER__
<section class="stats">__STATS__</section>
<section class="panel">
<div class="toolbar">
<div class="controls">
<label class="search"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="9" cy="9" r="6"/><path d="M14 14l4 4"/></svg>
<input id="q" type="search" placeholder="Filter by place, state or ZIP"></label>
<select id="st" aria-label="Filter by state">__STATE_OPTIONS__</select>
<button id="under500" type="button" class="btn" aria-pressed="false">Under 500 ft</button>
</div>
<div class="meta">Scope: <b>__SCOPE__</b><br>Window: <b>__WINDOW__</b> &middot; Updated: <b>__UPDATED__</b></div>
</div>
<div class="subbar">
<span id="count">Showing <b>__TOTAL__</b> of <b>__TOTAL__</b> locations</span>
<button id="csv" type="button" class="btn">Export CSV</button>
</div>
<div class="scroll"><table>
<thead><tr>
<th class="nosort" style="text-align:center">#</th>
<th class="num desc" data-k="1" data-t="n">Snow (72h)</th>
<th data-k="2" data-t="s">ZIP</th>
<th data-k="3" data-t="s">Place</th>
<th class="num" data-k="4" data-t="n">Elevation</th>
</tr></thead>
<tbody>
__ROWS__
</tbody></table></div>
</section>
<footer>Snowfall is summed from NOAA NDFD 2.5 km CONUS GRIB2 forecasts for the next 72 hours. Elevation is cached locally per town. Click a place for its full forecast.</footer>
</main>
<script>
const tb=document.querySelector('tbody');
const q=document.getElementById('q');
const st=document.getElementById('st');
const u500=document.getElementById('under500');
const countEl=document.getElementById('count');
const csvBtn=document.getElementById('csv');
let medals=true;
let onlyUnder500=false;

function dataRows(){return [...tb.querySelectorAll('tr')].filter(r=>r.cells.length>1);}

function renum(){
  let i=1;
  dataRows().forEach(r=>{
    if(r.style.display!=='none'){
      const c=r.cells[0];
      c.textContent=i;
      c.className='rank'+(medals&&i<=3?' t'+i:'');
      i++;
    }
  });
  const total=dataRows().length;
  const shown=i-1;
  countEl.innerHTML='Showing <b>'+shown+'</b> of <b>'+total+'</b> locations';
}

function applyFilters(){
  const s=q.value.trim().toLowerCase();
  const stateVal=st.value;
  dataRows().forEach(r=>{
    const matchText=!s||(r.dataset.s||'').includes(s);
    const matchState=!stateVal||r.dataset.st===stateVal;
    const matchElev=!onlyUnder500||(+r.dataset.e<500);
    r.style.display=(matchText&&matchState&&matchElev)?'':'none';
  });
  renum();
}

q.addEventListener('input',applyFilters);
st.addEventListener('change',applyFilters);
u500.addEventListener('click',()=>{
  onlyUnder500=!onlyUnder500;
  u500.classList.toggle('active',onlyUnder500);
  u500.setAttribute('aria-pressed',String(onlyUnder500));
  applyFilters();
});

const ths=document.querySelectorAll('th[data-k]');
ths.forEach(th=>{
  let asc=th.dataset.k==='1'?true:false;
  th.addEventListener('click',()=>{
    asc=!asc;
    const k=+th.dataset.k,t=th.dataset.t;
    const rs=dataRows();
    rs.sort((a,b)=>{
      let x=a.cells[k].dataset.v,y=b.cells[k].dataset.v;
      if(t==='n'){x=+x;y=+y;}
      return (x>y?1:x<y?-1:0)*(asc?1:-1);
    });
    rs.forEach(r=>tb.appendChild(r));
    ths.forEach(h=>h.classList.remove('asc','desc'));
    th.classList.add(asc?'asc':'desc');
    medals=(k===1&&!asc);
    renum();
  });
});

csvBtn.addEventListener('click',()=>{
  const lines=['Rank,Snow (in),ZIP,Place,State,Elevation (ft),Forecast URL'];
  const esc=v=>'"'+String(v).replace(/"/g,'""')+'"';
  dataRows().filter(r=>r.style.display!=='none').forEach(r=>{
    const rank=r.cells[0].textContent.trim();
    const snow=r.cells[1].dataset.v;
    const zip=r.cells[2].textContent.trim();
    const a=r.cells[3].querySelector('a.place');
    const place=a?a.textContent.trim():'';
    const state=r.dataset.st||'';
    const elev=r.dataset.e||'';
    const url=a?a.href:'';
    lines.push([rank,snow,zip,esc(place),state,elev,esc(url)].join(','));
  });
  const blob=new Blob([lines.join('\\n')],{type:'text/csv;charset=utf-8;'});
  const link=document.createElement('a');
  link.href=URL.createObjectURL(blob);
  link.download='low-elevation-snow-rankings.csv';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(link.href);
});

renum();
</script></body></html>"""


if __name__ == "__main__":
    main()
