import csv, html, io, json, os, re, time, urllib.error, urllib.request, zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone

ua = (os.environ.get("NWS_USER_AGENT") or "").strip() or "LowElevationSnowRanker/1.0 (https://github.com/example/snow-ranker; contact@example.com)"
state_filter = (os.environ.get("STATE_FILTER") or "").strip().upper()
max_points = 160 if not state_filter else 100
MIN_SNOW_IN = 0.5
FORECAST_HOURS = 72
RETRY_STATUSES = {429, 500, 502, 503, 504}
rows = []
warnings = []
skipped_count = 0
geonames_failed = False

# Contiguous US: 48 states plus DC
CONUS = set((
    "AL AZ AR CA CO CT DE DC FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
    "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
).split())

if state_filter and state_filter not in CONUS:
    msg = f"'{state_filter}' is not in the contiguous US; no rows will be produced."
    print(msg)
    warnings.append(msg)


def fetch_json(url, headers, timeout=8, retries=2):
    """Fetch JSON with simple retry/backoff for transient NWS errors."""
    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in RETRY_STATUSES and attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise
    raise last_err


_DUR_RE = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")


def parse_valid_time(vt):
    """Parse NWS ISO 8601 interval string '<start>/<duration>' into (start_dt, end_dt)."""
    start_s, dur_s = vt.split("/", 1)
    start_dt = datetime.fromisoformat(start_s.replace("Z", "+00:00"))
    m = _DUR_RE.match(dur_s)
    if not m:
        return None, None
    days, hours, mins, secs = (int(x) if x else 0 for x in m.groups())
    end_dt = start_dt + timedelta(days=days, hours=hours, minutes=mins, seconds=secs)
    return start_dt, end_dt


def sum_snow_in_window(vals, window_start, window_end):
    """Sum snowfall (mm -> in) prorated by overlap with [window_start, window_end]."""
    total_mm = 0.0
    for v in vals:
        amt = v.get("value")
        vt = v.get("validTime")
        if amt is None or not vt:
            continue
        start_dt, end_dt = parse_valid_time(vt)
        if not start_dt or not end_dt or end_dt <= start_dt:
            continue
        ov_start = max(start_dt, window_start)
        ov_end = min(end_dt, window_end)
        if ov_end > ov_start:
            frac = (ov_end - ov_start).total_seconds() / (end_dt - start_dt).total_seconds()
            total_mm += amt * frac
    return total_mm / 25.4


def sample_places(places_list, limit):
    """Evenly sample across all states first, then 1-degree lat/lon buckets within each state."""
    if not places_list:
        return []
    by_state = defaultdict(lambda: defaultdict(list))
    for p in places_list:
        # Group by state, then rounded 1-degree grid cell for even geographic spread
        bkey = (int(round(p[3])), int(round(p[4])))
        by_state[p[2]][bkey].append(p)
    # Round-robin across each state's own grid buckets so one state covers all regions
    state_queues = {}
    for st, buckets in by_state.items():
        ordered_cells = sorted(buckets.keys())
        q = []
        idx = 0
        while True:
            added = False
            for c in ordered_cells:
                if idx < len(buckets[c]):
                    q.append(buckets[c][idx])
                    added = True
            if not added:
                break
            idx += 1
        state_queues[st] = q
    # Round-robin across states so all 48 states + DC are covered within max_points
    ordered_states = sorted(state_queues.keys())
    sampled = []
    idx = 0
    while len(sampled) < limit:
        added = False
        for st in ordered_states:
            if idx < len(state_queues[st]):
                sampled.append(state_queues[st][idx])
                added = True
                if len(sampled) >= limit:
                    break
        if not added:
            break
        idx += 1
    return sampled


try:
    url = "https://download.geonames.org/export/zip/US.zip"
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    raw = urllib.request.urlopen(req, timeout=20).read()
    zf = zipfile.ZipFile(io.BytesIO(raw))
    txt = zf.read("US.txt").decode("utf-8").splitlines()
    places = [
        (r[1], r[2], r[4], float(r[9]), float(r[10]))
        for r in csv.reader(txt, delimiter="\t")
        if len(r) >= 11 and r[9] and r[10] and r[4] in CONUS
        and (not state_filter or r[4] == state_filter)
    ]
except Exception as e:
    print("GeoNames error:", e)
    warnings.append(f"Could not load GeoNames ZIP dataset ({html.escape(str(e))}).")
    geonames_failed = True
    places = []

# Even geographic sampling nationwide; keep state order when filtered to one state
if not state_filter and places:
    candidates = sample_places(places, max_points * 3)
else:
    candidates = places

now_utc = datetime.now(timezone.utc)
window_end = now_utc + timedelta(hours=FORECAST_HOURS)
api_headers = {"User-Agent": ua, "Accept": "application/geo+json"}

# Tighter grid keys (0.05 deg ~3.5 mi) for snowfall and elevation stored separately
grid_cache = {}
elev_cache = {}
fetched = 0

for postal, name, state, lat, lon in candidates:
    snow_key = f"{round(lat * 10) / 10:.1f},{round(lon * 10) / 10:.1f}"
    elev_key = f"{round(lat * 20) / 20:.2f},{round(lon * 20) / 20:.2f}"
    if snow_key not in grid_cache or elev_key not in elev_cache:
        if fetched >= max_points:
            continue
        fetched += 1
        try:
            pt = fetch_json(f"https://api.weather.gov/points/{lat},{lon}", api_headers, timeout=8, retries=2)
            grid_url = pt["properties"]["forecastGridData"]
            gd = fetch_json(grid_url, api_headers, timeout=8, retries=2)
            props = gd.get("properties", {})
            elev_m = (props.get("elevation") or {}).get("value")
            elev_ft = (elev_m * 3.28084) if elev_m is not None else None
            vals = (props.get("snowfallAmount") or {}).get("values", [])
            snow_in = sum_snow_in_window(vals, now_utc, window_end)
            grid_cache[snow_key] = snow_in
            elev_cache[elev_key] = elev_ft
            time.sleep(0.15)
        except Exception as e:
            print(f"Skip {postal} ({state}): {e}")
            skipped_count += 1
            grid_cache[snow_key] = None
            elev_cache[elev_key] = None
    elev_ft = elev_cache.get(elev_key)
    snow_in = grid_cache.get(snow_key)
    if elev_ft is not None and snow_in is not None and elev_ft < 1000 and round(elev_ft) < 1000 and snow_in >= MIN_SNOW_IN:
        rows.append((round(snow_in, 2), postal, name, state, round(elev_ft), lat, lon))

if skipped_count:
    warnings.append(f"{skipped_count} NWS location request{'s' if skipped_count != 1 else ''} failed and were skipped.")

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

if geonames_failed or (not rows and skipped_count > 0):
    empty_msg = "Data could not be fully loaded right now due to upstream request failures. Try again later."
else:
    empty_msg = f"No low-elevation locations have {MIN_SNOW_IN} in or more of forecast snow in the next {FORECAST_HOURS} hrs. Check back after the next update."
body = "\n".join(trs) or f'<tr data-s=""><td colspan="5" class="empty">{empty_msg}</td></tr>'

banner_html = ""
if warnings:
    banner_html = '<div class="notice" role="status">' + " ".join(warnings) + "</div>"

scope_label = state_filter or "Contiguous US (sampled)"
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
<p class="eyebrow">NWS forecast &middot; contiguous US &middot; __WINDOW__</p>
<h1>Low-Elevation Snow Ranker</h1>
<p class="sub">Contiguous US ZIP codes under 1,000 ft with at least 0.5 in of forecast snow over the next 72 hours, ranked by National Weather Service gridded snowfall.</p>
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
<footer>Snowfall is the NWS gridded forecast total for the next 72 hours (parsed from ISO 8601 validTime intervals). Elevation is the NWS grid cell elevation. Click a place for its full forecast.</footer>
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
  const blob=new Blob([lines.join('\n')],{type:'text/csv;charset=utf-8;'});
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
