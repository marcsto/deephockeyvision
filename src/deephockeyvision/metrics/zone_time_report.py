"""Self-contained HTML report for the zone-time metric.

Renders the ``zone_time.json`` payload produced by ``metrics.zone_time``:
aggregate zone shares per team, a stacked timeline of where play sat as the
game progressed, the raw camera-aim trace with per-period end ownership,
and a per-period table. No external assets; light/dark aware.

Zone encoding is diverging (which end of the ice): home end red, away end
blue, neutral gray — the validated reference diverging pair.

Regenerate from an existing JSON::

    python -m deephockeyvision.metrics.zone_time_report --json <path>/zone_time.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Zone time — __TITLE__</title>
<style>
  :root {
    color-scheme: light;
    --surface-1: #fcfcfb; --page: #f9f9f7;
    --ink-1: #0b0b0b; --ink-2: #52514e; --ink-muted: #898781;
    --grid: #e1e0d9; --baseline: #c3c2b7; --border: rgba(11,11,11,0.10);
    --home-end: #e34948; --away-end: #2a78d6; --neutral-band: #d8d7d0;
    --home-wash: rgba(227,73,72,0.08); --away-wash: rgba(42,120,214,0.08);
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      color-scheme: dark;
      --surface-1: #1a1a19; --page: #0d0d0d;
      --ink-1: #ffffff; --ink-2: #c3c2b7; --ink-muted: #898781;
      --grid: #2c2c2a; --baseline: #383835; --border: rgba(255,255,255,0.10);
      --home-end: #e66767; --away-end: #3987e5; --neutral-band: #4d4d49;
      --home-wash: rgba(230,103,103,0.10); --away-wash: rgba(57,135,229,0.10);
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --surface-1: #1a1a19; --page: #0d0d0d;
    --ink-1: #ffffff; --ink-2: #c3c2b7; --ink-muted: #898781;
    --grid: #2c2c2a; --baseline: #383835; --border: rgba(255,255,255,0.10);
    --home-end: #e66767; --away-end: #3987e5; --neutral-band: #4d4d49;
    --home-wash: rgba(230,103,103,0.10); --away-wash: rgba(57,135,229,0.10);
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--page); color: var(--ink-1);
         font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  .wrap { max-width: 1060px; margin: 0 auto; padding: 20px 16px 40px; }
  h1 { font-size: 19px; margin: 0 0 2px; }
  .sub { color: var(--ink-2); margin: 0 0 16px; }
  .card { background: var(--surface-1); border: 1px solid var(--border);
          border-radius: 10px; padding: 14px 16px; margin: 0 0 14px; }
  .card h2 { font-size: 14px; margin: 0 0 8px; color: var(--ink-1); }
  .tiles { display: flex; flex-wrap: wrap; gap: 14px; }
  .tile { flex: 1 1 240px; }
  .tile .team { font-weight: 600; margin-bottom: 6px; }
  .zrow { display: flex; align-items: baseline; gap: 8px; margin: 2px 0; }
  .zrow .pct { font-size: 22px; font-weight: 600; min-width: 74px; }
  .zrow .lbl { color: var(--ink-2); }
  .chip { display: inline-block; width: 10px; height: 10px; border-radius: 3px;
          margin-right: 6px; vertical-align: baseline; }
  .legend { display: flex; gap: 16px; color: var(--ink-2); font-size: 13px;
            margin: 2px 0 8px; flex-wrap: wrap; }
  svg { display: block; width: 100%; height: auto; }
  svg text { font: 11px system-ui, -apple-system, "Segoe UI", sans-serif;
             fill: var(--ink-muted); }
  svg .plabel { font-size: 11px; fill: var(--ink-2); }
  table { border-collapse: collapse; width: 100%;
          font-variant-numeric: tabular-nums; }
  th, td { text-align: right; padding: 5px 10px; border-bottom: 1px solid var(--grid); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--ink-2); font-weight: 500; }
  .note { color: var(--ink-muted); font-size: 12.5px; margin-top: 8px; }
  #tip { position: fixed; pointer-events: none; display: none; z-index: 5;
         background: var(--surface-1); border: 1px solid var(--border);
         border-radius: 8px; padding: 7px 10px; font-size: 12.5px;
         box-shadow: 0 2px 10px rgba(0,0,0,0.18); color: var(--ink-1); }
  #tip .trow { display: flex; justify-content: space-between; gap: 14px; }
  #tip .tt { color: var(--ink-2); }
</style>
</head>
<body>
<div class="wrap">
  <h1 id="title"></h1>
  <p class="sub" id="subtitle"></p>

  <div class="card">
    <h2>Full-game zone share <span style="font-weight:400;color:var(--ink-muted)">(share of observed running clock)</span></h2>
    <div class="tiles" id="tiles"></div>
  </div>

  <div class="card">
    <h2>Where play sat over the game</h2>
    <div class="legend" id="legend1"></div>
    <div id="timeline"></div>
    <div class="note">Each column is one bin of observed running clock, split by which zone the
      broadcast camera was aimed at. Gaps are stretches without a trusted camera solve or a
      running clock. Zones are team-relative, so end switches between periods are already
      accounted for.</div>
  </div>

  <div class="card">
    <h2>Camera aim along the rink</h2>
    <div id="aim"></div>
    <div class="note">Aim point of the solved broadcast camera (1 Hz median). Background wash
      shows which team defends each side in that period — the flip between periods is the end
      switch. Dashed lines are the blue lines.</div>
  </div>

  <div class="card">
    <h2>By period</h2>
    <div id="ptable"></div>
    <div class="note" id="covnote"></div>
  </div>
</div>
<div id="tip"></div>
<script>
const D = __PAYLOAD_JSON__;

const HOME = D.home_abbrev, AWAY = D.away_abbrev;
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COLORS = () => ({home_end: css('--home-end'), away_end: css('--away-end'),
                       neutral: css('--neutral-band')});
const fmtPct = f => (100 * f).toFixed(1) + '%';
const fmtClock = t => {
  const periods = Object.entries(D.periods).map(([p, m]) => ({p: +p, ...m}))
    .sort((a, b) => a.p - b.p);
  let info = periods[0];
  for (const m of periods) if (t >= m.start_sec) info = m;
  const e = Math.max(0, t - info.start_sec);
  const name = info.period_type === 'OT' ? (periods.length > 4 ? 'OT' + (info.p - 3) : 'OT')
                                         : 'P' + info.p;
  return name + ' ' + Math.floor(e / 60) + ':' + String(Math.floor(e % 60)).padStart(2, '0');
};

document.getElementById('title').textContent =
  'Zone time — ' + AWAY + ' @ ' + HOME + ' (' + D.game_id + ')';
document.getElementById('subtitle').textContent =
  'From the broadcast camera aim point; ' + D.n_samples.toLocaleString() +
  ' camera samples covering ' + (D.observed_sec / 60).toFixed(1) + ' of ' +
  (D.clock_total_sec / 60).toFixed(0) + ' running-clock minutes (' +
  Math.round(100 * D.coverage_frac) + '%).';

// ---- aggregate tiles ------------------------------------------------------
const tiles = document.getElementById('tiles');
for (const [team, abbrev] of [['home', HOME], ['away', AWAY]]) {
  const view = D.team_view[team];
  const el = document.createElement('div');
  el.className = 'tile';
  const zoneColor = zone =>
    zone === 'neutral' ? COLORS().neutral
    : (zone === 'defensive') === (team === 'home') ? COLORS().home_end : COLORS().away_end;
  el.innerHTML = '<div class="team">' + abbrev + '</div>' +
    ['offensive', 'neutral', 'defensive'].map(zone =>
      '<div class="zrow"><span class="pct"><span class="chip" style="background:' +
      zoneColor(zone) + '"></span>' + fmtPct(view[zone + '_frac']) + '</span>' +
      '<span class="lbl">' + zone + ' zone</span></div>').join('');
  tiles.appendChild(el);
}

// ---- shared svg helpers ---------------------------------------------------
const NS = 'http://www.w3.org/2000/svg';
function el(name, attrs, parent) {
  const node = document.createElementNS(NS, name);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(node);
  return node;
}
const periodList = Object.entries(D.periods).map(([p, m]) => ({p: +p, ...m}))
  .sort((a, b) => a.p - b.p);
const gameEnd = Math.max(...periodList.map(m => m.start_sec + m.length_sec));
const tip = document.getElementById('tip');
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.style.display = 'block';
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + w > innerWidth - 8) x = evt.clientX - w - pad;
  if (y + h > innerHeight - 8) y = evt.clientY - h - pad;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
}
const hideTip = () => tip.style.display = 'none';

function periodMarks(svg, xOf, y0, y1) {
  for (const m of periodList) {
    if (m.p > 1) el('line', {x1: xOf(m.start_sec), x2: xOf(m.start_sec), y1: y0, y2: y1,
                             stroke: 'var(--baseline)', 'stroke-width': 1}, svg);
    const label = m.period_type === 'OT' ? (periodList.length > 4 ? 'OT' + (m.p - 3) : 'OT')
                                          : 'P' + m.p;
    const t = el('text', {x: xOf(m.start_sec + m.length_sec / 2), y: y0 - 5,
                          'text-anchor': 'middle', 'class': 'plabel'}, svg);
    t.textContent = label;
  }
}

// ---- timeline (stacked, 100% of observed clock per bin) -------------------
(function timeline() {
  const W = 1020, H = 240, L = 44, R = 10, T = 22, B = 24;
  const svg = el('svg', {viewBox: '0 0 ' + W + ' ' + H, role: 'img',
                         'aria-label': 'Zone occupancy over game time'});
  const xOf = t => L + (W - L - R) * t / gameEnd;
  const yOf = f => T + (H - T - B) * (1 - f);
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    el('line', {x1: L, x2: W - R, y1: yOf(f), y2: yOf(f), stroke: 'var(--grid)',
                'stroke-width': f === 0 ? 0 : 1}, svg);
    const t = el('text', {x: L - 6, y: yOf(f) + 4, 'text-anchor': 'end'}, svg);
    t.textContent = Math.round(f * 100) + '%';
  }
  const colors = COLORS();
  const bins = D.timeline.filter(b => b.observed_sec > 0);
  const binW = () => (W - L - R) * (D.config.bin_sec / gameEnd);
  for (const b of bins) {
    const total = b.home_end + b.neutral + b.away_end;
    if (total <= 0) continue;
    let acc = 0;
    const x = xOf(b.t0) + 0.5, bw = Math.max(binW() - 1.5, 1.2);
    for (const key of ['home_end', 'neutral', 'away_end']) {
      const f = b[key] / total;
      if (f <= 0) { continue; }
      const y1 = yOf(acc), y0 = yOf(acc + f);
      el('rect', {x, y: y0, width: bw, height: Math.max(y1 - y0 - 1, 0.8),
                  fill: colors[key], rx: 1}, svg);
      acc += f;
    }
  }
  el('line', {x1: L, x2: W - R, y1: yOf(0), y2: yOf(0), stroke: 'var(--baseline)',
              'stroke-width': 1}, svg);
  periodMarks(svg, xOf, T, H - B);
  for (let min = 0; min <= gameEnd / 60; min += 10) {
    const t = el('text', {x: xOf(min * 60), y: H - 7, 'text-anchor': 'middle'}, svg);
    t.textContent = min;
  }
  svg.addEventListener('mousemove', evt => {
    const rect = svg.getBoundingClientRect();
    const t = (evt.clientX - rect.left) / rect.width * W;
    const sec = (t - L) / (W - L - R) * gameEnd;
    const b = bins.find(b => sec >= b.t0 && sec < b.t1);
    if (!b) { hideTip(); return; }
    const total = b.home_end + b.neutral + b.away_end;
    showTip(evt, '<b>' + fmtClock(b.t0) + '–' + fmtClock(Math.min(b.t1, gameEnd)) + '</b>' +
      [['in ' + HOME + ' end', b.home_end], ['neutral', b.neutral],
       ['in ' + AWAY + ' end', b.away_end]].map(([lbl, v]) =>
        '<div class="trow"><span class="tt">' + lbl + '</span><span>' +
        fmtPct(v / total) + '</span></div>').join('') +
      '<div class="trow"><span class="tt">observed</span><span>' +
      b.observed_sec.toFixed(0) + 's</span></div>');
  });
  svg.addEventListener('mouseleave', hideTip);
  document.getElementById('timeline').appendChild(svg);
  document.getElementById('legend1').innerHTML =
    [['home_end', 'in ' + HOME + ' end (' + AWAY + ' attacking)'],
     ['neutral', 'neutral zone'],
     ['away_end', 'in ' + AWAY + ' end (' + HOME + ' attacking)']].map(([k, lbl]) =>
      '<span><span class="chip" style="background:' + colors[k] + '"></span>' + lbl +
      '</span>').join('');
})();

// ---- camera aim trace -----------------------------------------------------
(function aim() {
  const W = 1020, H = 230, L = 44, R = 46, T = 22, B = 24;
  const svg = el('svg', {viewBox: '0 0 ' + W + ' ' + H, role: 'img',
                         'aria-label': 'Camera aim x position over game time'});
  const xOf = t => L + (W - L - R) * t / gameEnd;
  const yOf = xin => T + (H - T - B) * (xin / 2400);
  // per-period side washes
  for (const m of periodList) {
    const homeLeft = m.home_defending_side === 'left';
    const x = xOf(m.start_sec), w = xOf(m.start_sec + m.length_sec) - x;
    el('rect', {x, y: yOf(0), width: w, height: yOf(900) - yOf(0),
                fill: homeLeft ? 'var(--home-wash)' : 'var(--away-wash)'}, svg);
    el('rect', {x, y: yOf(1500), width: w, height: yOf(2400) - yOf(1500),
                fill: homeLeft ? 'var(--away-wash)' : 'var(--home-wash)'}, svg);
    const top = el('text', {x: x + w / 2, y: yOf(450) + 4, 'text-anchor': 'middle',
                            'class': 'plabel'}, svg);
    top.textContent = (homeLeft ? HOME : AWAY) + ' end';
    const bottom = el('text', {x: x + w / 2, y: yOf(1950) + 4, 'text-anchor': 'middle',
                               'class': 'plabel'}, svg);
    bottom.textContent = (homeLeft ? AWAY : HOME) + ' end';
  }
  for (const xin of [900, 1500]) {
    el('line', {x1: L, x2: W - R, y1: yOf(xin), y2: yOf(xin), stroke: 'var(--away-end)',
                'stroke-width': 1, 'stroke-dasharray': '5 4', opacity: 0.55}, svg);
  }
  el('line', {x1: L, x2: W - R, y1: yOf(1200), y2: yOf(1200), stroke: 'var(--grid)',
              'stroke-width': 1}, svg);
  for (const [xin, lbl] of [[0, '−100 ft'], [1200, '0'], [2400, '+100 ft']]) {
    const t = el('text', {x: L - 6, y: yOf(xin) + 4, 'text-anchor': 'end'}, svg);
    t.textContent = lbl;
  }
  periodMarks(svg, xOf, T, H - B);
  // gap-aware polyline over the 1 Hz series
  let path = '';
  let prev = null;
  for (const s of D.series_1hz) {
    const cmd = (prev === null || s.t - prev > 3) ? 'M' : 'L';
    path += cmd + xOf(s.t).toFixed(1) + ' ' + yOf(s.x_in).toFixed(1);
    prev = s.t;
  }
  el('path', {d: path, fill: 'none', stroke: 'var(--ink-2)', 'stroke-width': 1.4,
              'stroke-linejoin': 'round'}, svg);
  for (let min = 0; min <= gameEnd / 60; min += 10) {
    const t = el('text', {x: xOf(min * 60), y: H - 7, 'text-anchor': 'middle'}, svg);
    t.textContent = min;
  }
  const bySec = new Map(D.series_1hz.map(s => [s.t, s]));
  svg.addEventListener('mousemove', evt => {
    const rect = svg.getBoundingClientRect();
    const sec = Math.round(((evt.clientX - rect.left) / rect.width * W - L) /
                           (W - L - R) * gameEnd);
    let s = null;
    for (let d = 0; d <= 3 && !s; d++) s = bySec.get(sec + d) || bySec.get(sec - d);
    if (!s) { hideTip(); return; }
    const feet = (s.x_in - 1200) / 12;
    const endLbl = s.end === 'neutral' ? 'neutral zone'
      : 'in ' + (s.end === 'home_end' ? HOME : AWAY) + ' end';
    showTip(evt, '<b>' + fmtClock(s.t) + '</b><div class="trow"><span class="tt">aim</span>' +
      '<span>' + (feet >= 0 ? '+' : '') + feet.toFixed(0) + ' ft — ' + endLbl +
      '</span></div>');
  });
  svg.addEventListener('mouseleave', hideTip);
  document.getElementById('aim').appendChild(svg);
})();

// ---- per-period table -----------------------------------------------------
(function ptable() {
  const rows = D.per_period.map(row => {
    const info = D.periods[row.period] || {};
    const total = Math.max(row.observed_sec, 1e-9);
    const name = info.period_type === 'OT' ? (periodList.length > 4 ? 'OT' + (row.period - 3) : 'OT')
                                            : 'P' + row.period;
    return '<tr><td>' + name + '</td>' +
      '<td>' + (row.observed_sec / 60).toFixed(1) + '</td>' +
      '<td>' + fmtPct((row.end_sec.home_end || 0) / total) + '</td>' +
      '<td>' + fmtPct((row.end_sec.neutral || 0) / total) + '</td>' +
      '<td>' + fmtPct((row.end_sec.away_end || 0) / total) + '</td>' +
      '<td>' + HOME + ' defends ' + (info.home_defending_side || '?') + '</td></tr>';
  }).join('');
  document.getElementById('ptable').innerHTML =
    '<table><thead><tr><th>Period</th><th>Observed min</th><th>In ' + HOME +
    ' end</th><th>Neutral</th><th>In ' + AWAY + ' end</th><th>Ends</th></tr></thead>' +
    '<tbody>' + rows + '</tbody></table>';
  document.getElementById('covnote').textContent =
    'Zone thresholds at x = ' + D.config.thresholds_in.join(' / ') +
    ' in (blue lines). Generated ' + D.created_utc + '.';
})();
</script>
</body>
</html>
"""


def build_report(payload: dict) -> str:
    title = f"{payload.get('away_abbrev', '?')} @ {payload.get('home_abbrev', '?')} {payload.get('game_id', '')}"
    return _TEMPLATE.replace("__TITLE__", title).replace(
        "__PAYLOAD_JSON__", json.dumps(payload)
    )


def write_report(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(build_report(payload))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True, help="zone_time.json produced by metrics.zone_time")
    parser.add_argument("--out", default=None, help="Output HTML path (defaults next to the JSON).")
    args = parser.parse_args(argv)
    json_path = Path(args.json)
    with open(json_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    out = Path(args.out) if args.out else json_path.with_suffix(".html")
    write_report(out, payload)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
