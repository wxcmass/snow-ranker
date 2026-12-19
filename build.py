import csv, html, io, json, os, time, urllib.request, zipfile
from datetime import datetime, timezone

ua = "(snow-ranker, user@example.com)"
state_filter = (os.environ.get("STATE_FILTER") or "").strip().upper()
max_points = 160 if not state_filter else 100
MIN_SNOW_IN = 0.5
rows = []

# Contiguous US: 48 states plus DC
CONUS = set((
    "AL AZ AR CA CO CT DE DC FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
    "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
).split())

if state_filter and state_filter not in CONUS:
    print(f"'{state_filter}' is not in the contiguous US; no rows will be produced.")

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
    places = []

# Spread nationwide when blank; otherwise keep state order
if not state_filter and places:
    step = max(1, len(places) // (max_points * 3))
    candidates = places[::step]
else:
    candidates = places

cache = {}
fetched = 0
for postal, name, state, lat, lon in candidates:
    key = f"{round(lat * 4) / 4:.2f},{round(lon * 4) / 4:.2f}"
    if key not in cache:
        if fetched >= max_points:
            continue
        fetched += 1
        try:
            p_req = urllib.request.Request(
                f"https://api.weather.gov/points/{lat},{lon}",
                headers={"User-Agent": ua, "Accept": "application/geo+json"},
            )
            pt = json.loads(urllib.request.urlopen(p_req, timeout=8).read())
            grid_url = pt["properties"]["forecastGridData"]
            g_req = urllib.request.Request(
                grid_url,
                headers={"User-Agent": ua, "Accept": "application/geo+json"},
            )
            gd = json.loads(urllib.request.urlopen(g_req, timeout=8).read())
            props = gd.get("properties", {})
            elev_m = (props.get("elevation") or {}).get("value")
            elev_ft = (elev_m * 3.28084) if elev_m is not None else None
            vals = (props.get("snowfallAmount") or {}).get("values", [])
            snow_in = sum(v["value"] for v in vals[:56] if v.get("value") is not None) / 25.4
            cache[key] = (elev_ft, snow_in)
            time.sleep(0.15)
        except Exception as e:
            print(f"Skip {postal} ({state}): {e}")
            cache[key] = (None, 0.0)
    elev_ft, snow_in = cache[key]
    if elev_ft is not None and elev_ft < 1000 and round(elev_ft) < 1000 and snow_in >= MIN_SNOW_IN:
        rows.append((round(snow_in, 2), postal, name, state, round(elev_ft), lat, lon))

rows.sort(key=lambda r: r[0], reverse=True)
top = max([r[0] for r in rows] + [0.01])

trs = []
for i, (s, z, n, st, e, lat, lon) in enumerate(rows, 1):
    link = html.escape(f"https://forecast.weather.gov/MapClick.php?lat={lat}&lon={lon}")
    w = round(s / top * 100)
    ew = max(3, min(100, round(e / 1000 * 100)))
    search = html.escape(f"{n} {st} {z}".lower())
    trs.append(
        f'<tr data-s="{search}">'
        f'<td class="num rank">{i}</td>'
        f'<td class="num snow" data-v="{s}"><span class="bar" style="width:{w}%"></span><span class="val">{s:.1f}<small>in</small></span></td>'
        f'<td class="zip" data-v="{z}">{z}</td>'
        f'<td data-v="{html.escape(n.lower())}"><a class="place" href="{link}" target="_blank" rel="noopener">{html.escape(n)}</a><span class="pill">{html.escape(st)}</span></td>'
        f'<td class="num elev" data-v="{e}"><span class="ev">{e:,} ft</span><span class="meter"><i style="width:{ew}%"></i></span></td>'
        f'</tr>'
    )
body = "\n".join(trs) or '<tr data-s=""><td colspan="5" class="empty">No low-elevation locations have 0.5 in or more of forecast snow right now. Check back after the next update.</td></tr>'

scope_label = state_filter or "Contiguous US (sampled)"
updated = datetime.now(timezone.utc).strftime("%b %d, %Y %H:%M UTC")

if rows:
    best = rows[0]
    stats = [
        (str(len(rows)), "Locations ranked"),
        (f"{best[0]:.1f} in", "Top snowfall"),
        (f"{html.escape(best[2])}, {html.escape(best[3])}", "Snowiest place"),
        (str(len({r[3] for r in rows})), "States covered"),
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
:root{--bg:#f4f7fb;--card:#fff;--text:#0f172a;--muted:#64748b;--line:#e2e8f0;--accent:#2563eb;--bar1:#bae6fd;--bar2:#93c5fd;--zebra:#f8fafc;--hover:#eff6ff;--pill:#e0e7ff;--pilltext:#3730a3;--hero1:#1e3a8a;--hero2:#0ea5e9;--shadow:0 1px 2px rgba(15,23,42,.06),0 8px 24px rgba(15,23,42,.06);--gold:#f59e0b;--silver:#94a3b8;--bronze:#c2410c}
@media (prefers-color-scheme: dark){:root{--bg:#0b1020;--card:#131a2e;--text:#e5ecf9;--muted:#8fa0bf;--line:#243049;--accent:#60a5fa;--bar1:#1e3a5f;--bar2:#2563eb;--zebra:#161f36;--hover:#1b2a4a;--pill:#27335a;--pilltext:#c7d2fe;--hero1:#0f1f4d;--hero2:#0369a1;--shadow:0 1px 2px rgba(0,0,0,.4),0 8px 24px rgba(0,0,0,.35)}}
*{box-sizing:border-box}
body{font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text);margin:0;line-height:1.45}
.hero{background:radial-gradient(circle at 82% 18%,rgba(125,211,252,.28),transparent 42%),linear-gradient(135deg,var(--hero1),var(--hero2));color:#fff;padding:2.75rem 1rem 5.75rem;position:relative;overflow:hidden}
.hero:before,.hero:after{content:"";position:absolute;border-radius:50%;background:rgba(255,255,255,.07)}
.hero:before{width:320px;height:320px;right:-80px;top:-120px}
.hero:after{width:200px;height:200px;left:-60px;bottom:-110px}
.wrap{max-width:960px;margin:0 auto;position:relative}
.eyebrow{font-size:.75rem;text-transform:uppercase;letter-spacing:.14em;opacity:.8;margin:0 0 .5rem}
h1{font-size:clamp(1.7rem,4vw,2.5rem);margin:0 0 .5rem;letter-spacing:-.03em;line-height:1.1}
.sub{margin:0;opacity:.9;max-width:560px}
main{max-width:960px;margin:-3.5rem auto 0;padding:0 1rem 2.5rem;position:relative}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.75rem;margin-bottom:1rem}
.stat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:.95rem 1.05rem;box-shadow:var(--shadow);transition:transform .15s ease,box-shadow .15s ease}
.stat:hover{transform:translateY(-2px);box-shadow:0 4px 12px rgba(15,23,42,.08),0 14px 28px rgba(15,23,42,.09)}
.sv{font-size:1.3rem;font-weight:700;letter-spacing:-.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sl{font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-top:.15rem}
.panel{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow);overflow:hidden}
.toolbar{display:flex;flex-wrap:wrap;gap:.75rem;align-items:center;justify-content:space-between;padding:.9rem 1.1rem;border-bottom:1px solid var(--line);background:var(--zebra)}
.search{position:relative;flex:1 1 240px;max-width:360px}
.search svg{position:absolute;left:.7rem;top:50%;transform:translateY(-50%);width:16px;height:16px;color:var(--muted)}
input#q{width:100%;padding:.55rem .75rem .55rem 2.1rem;border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--text);font-size:.95rem;outline:none}
input#q:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(37,99,235,.18)}
.meta{color:var(--muted);font-size:.8rem;text-align:right}
.meta b{color:var(--text);font-weight:600}
.scroll{overflow:auto;max-height:70vh}
table{width:100%;border-collapse:separate;border-spacing:0;min-width:620px}
th{position:sticky;top:0;z-index:2;background:var(--card);text-align:left;padding:.7rem .9rem;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);border-bottom:1px solid var(--line);cursor:pointer;user-select:none;white-space:nowrap}
th:hover{color:var(--text)}
th.nosort{cursor:default}
th.nosort:hover{color:var(--muted)}
th[data-k]:after{content:"";display:inline-block;margin-left:.35rem;border:4px solid transparent;opacity:0}
th.asc:after{border-bottom-color:currentColor;border-top-width:0;opacity:1}
th.desc:after{border-top-color:currentColor;border-bottom-width:0;opacity:1}
td{padding:.65rem .9rem;border-bottom:1px solid var(--line)}
tbody tr:nth-child(even){background:var(--zebra)}
tbody tr{transition:background .12s}
tbody tr:hover{background:var(--hover)}
tbody tr:last-child td{border-bottom:0}
.num{text-align:right;font-variant-numeric:tabular-nums}
th.num{text-align:right}
.rank{width:3.4rem;color:var(--muted);font-weight:600;text-align:center}
.rank.t1,.rank.t2,.rank.t3{color:#fff;font-weight:700;text-shadow:0 1px 2px rgba(0,0,0,.25)}
.rank.t1{background:radial-gradient(circle at center,var(--gold) 0 .85rem,transparent .9rem)}
.rank.t2{background:radial-gradient(circle at center,var(--silver) 0 .85rem,transparent .9rem)}
.rank.t3{background:radial-gradient(circle at center,var(--bronze) 0 .85rem,transparent .9rem)}
.rank.t1,.rank.t2,.rank.t3{background-repeat:no-repeat;background-position:center;background-size:1.85rem 1.85rem}
.snow{position:relative;min-width:150px}
.snow .bar{position:absolute;left:.5rem;top:20%;bottom:20%;background:linear-gradient(90deg,var(--bar1),var(--bar2));border-radius:7px;opacity:.7;max-width:calc(100% - 1rem);transition:width .25s ease}
.snow .val{position:relative;font-weight:700;padding-right:.2rem}
.snow small{font-weight:500;color:var(--muted);margin-left:.2rem;font-size:.72rem}
.zip{color:var(--muted);font-variant-numeric:tabular-nums}
a.place{color:var(--text);font-weight:600;text-decoration:none}
a.place:hover{color:var(--accent);text-decoration:underline}
.pill{display:inline-block;margin-left:.45rem;padding:.08rem .5rem;border-radius:999px;background:var(--pill);color:var(--pilltext);font-size:.7rem;font-weight:700;letter-spacing:.03em}
.elev .ev{display:block}
.meter{display:block;height:4px;border-radius:4px;background:var(--line);margin:.3rem 0 0 auto;width:80px;overflow:hidden}
.meter i{display:block;height:100%;background:linear-gradient(90deg,#34d399,#38bdf8);border-radius:4px}
.empty{text-align:center;color:var(--muted);padding:2.5rem 1rem}
footer{color:var(--muted);font-size:.78rem;margin-top:1rem;text-align:center}
@media (max-width:560px){.meta{text-align:left}.hero{padding-bottom:5rem}}
</style></head><body>
<header class="hero"><div class="wrap">
<p class="eyebrow">NWS forecast &middot; contiguous US</p>
<h1>Low-Elevation Snow Ranker</h1>
<p class="sub">Contiguous US ZIP codes under 1,000 ft with at least 0.5 in of forecast snow, ranked by National Weather Service forecast snowfall.</p>
</div></header>
<main>
<section class="stats">__STATS__</section>
<section class="panel">
<div class="toolbar">
<label class="search"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="9" cy="9" r="6"/><path d="M14 14l4 4"/></svg>
<input id="q" type="search" placeholder="Filter by place, state or ZIP"></label>
<div class="meta">Scope: <b>__SCOPE__</b><br>Updated: <b>__UPDATED__</b></div>
</div>
<div class="scroll"><table>
<thead><tr>
<th class="nosort" style="text-align:center">#</th>
<th class="num desc" data-k="1" data-t="n">Snow</th>
<th data-k="2" data-t="s">ZIP</th>
<th data-k="3" data-t="s">Place</th>
<th class="num" data-k="4" data-t="n">Elevation</th>
</tr></thead>
<tbody>
__ROWS__
</tbody></table></div>
</section>
<footer>Snowfall is the NWS gridded forecast total for the available forecast period. Elevation is the NWS grid cell elevation. Click a place for its full forecast.</footer>
</main>
<script>
const tb=document.querySelector('tbody');
const q=document.getElementById('q');
let medals=true;
function renum(){let i=1;tb.querySelectorAll('tr').forEach(r=>{if(r.style.display!=='none'&&r.cells.length>1){const c=r.cells[0];c.textContent=i;c.className='num rank'+(medals&&i<=3?' t'+i:'');i++;}});}
q.addEventListener('input',()=>{const s=q.value.toLowerCase();tb.querySelectorAll('tr').forEach(r=>{r.style.display=(r.dataset.s||'').includes(s)?'':'none';});renum();});
const ths=document.querySelectorAll('th[data-k]');
ths.forEach(th=>{let asc=th.dataset.k==='1'?true:false;th.addEventListener('click',()=>{asc=!asc;const k=+th.dataset.k,t=th.dataset.t;const rs=[...tb.querySelectorAll('tr')].filter(r=>r.cells.length>1);rs.sort((a,b)=>{let x=a.cells[k].dataset.v,y=b.cells[k].dataset.v;if(t==='n'){x=+x;y=+y;}return (x>y?1:x<y?-1:0)*(asc?1:-1);});rs.forEach(r=>tb.appendChild(r));ths.forEach(h=>h.classList.remove('asc','desc'));th.classList.add(asc?'asc':'desc');medals=(k===1&&!asc);renum();});});
renum();
</script></body></html>"""

page = (TEMPLATE
        .replace("__ROWS__", body)
        .replace("__STATS__", stats_html)
        .replace("__SCOPE__", html.escape(scope_label))
        .replace("__UPDATED__", updated))

os.makedirs("public", exist_ok=True)
with open("public/index.html", "w", encoding="utf-8") as f:
    f.write(page)
print(f"Wrote public/index.html with {len(rows)} rows ({scope_label})")
