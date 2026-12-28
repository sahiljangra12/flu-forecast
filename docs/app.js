/* Trio — live flu forecast site. Data: docs/data (built by scripts/build_site.py) plus the CDC
   FluSight hub, read live in the browser so the site stays current between rebuilds. */
"use strict";

const HUB_RAW = "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/main/";
const HUB_API = "https://api.github.com/repos/cdcepi/FluSight-forecast-hub/contents/";
const TEAM = "SahilLab-Trio";
const Q = [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975];   // site quantiles; index 3 = median
const LO95 = 0, LO80 = 1, LO50 = 2, MED = 3, HI50 = 4, HI80 = 5, HI95 = 6;
const COLORS = { ensemble: "#0071e3", bayes: "#257de0", gbm: "#f47230", nn: "#00a884", cdc: "#6a4ce2" };
const MODEL_INFO = {
  bayes: { name: "Bayesian", color: "#257de0", tech: "Hierarchical time series · NumPyro NUTS",
    text: "Every state's weekly change depends on its own momentum, the national trend and a shared seasonal pattern. Small, noisy states borrow strength from the rest, and thousands of posterior draws carry the uncertainty forward." },
  gbm: { name: "Gradient boosting", color: "#f47230", tech: "LightGBM · 23 quantile models",
    text: "Hundreds of decision trees learn from the last eight weeks of changes, the national trend, emergency-department visits, time of year and how far a state sits below its peak. One model per quantile gives the full range." },
  nn: { name: "Neural network", color: "#00a884", tech: "GRU recurrent network · JAX",
    text: "A recurrent network reads the last eight weeks in order, like a sentence, alongside the latest change in emergency-department visits. Its quantiles are built so they can never cross. Five networks are averaged." },
};
const TILE = { AK:[0,0],ME:[11,0],VT:[10,1],NH:[11,1],WA:[1,2],ID:[2,2],MT:[3,2],ND:[4,2],MN:[5,2],IL:[6,2],WI:[7,2],MI:[8,2],NY:[9,2],RI:[10,2],MA:[11,2],
  OR:[1,3],NV:[2,3],WY:[3,3],SD:[4,3],IA:[5,3],IN:[6,3],OH:[7,3],PA:[8,3],NJ:[9,3],CT:[10,3],CA:[1,4],UT:[2,4],CO:[3,4],NE:[4,4],MO:[5,4],KY:[6,4],WV:[7,4],VA:[8,4],MD:[9,4],DE:[10,4],
  AZ:[2,5],NM:[3,5],KS:[4,5],AR:[5,5],TN:[6,5],NC:[7,5],SC:[8,5],DC:[9,5],OK:[4,6],LA:[5,6],MS:[6,6],AL:[7,6],GA:[8,6],HI:[0,7],TX:[4,7],FL:[9,7],PR:[11,7] };

const parseDate = d3.utcParse("%Y-%m-%d");
const fmtDate = d3.utcFormat("%Y-%m-%d");
const fmtShort = d3.utcFormat("%b %-d");
const fmtLong = d3.utcFormat("%b %-d, %Y");
const fmtN = d3.format(",.0f");
const fmtPct = v => (v >= 0 ? "+" : "−") + Math.abs(v * 100).toFixed(0) + "%";
const addDays = (d, n) => new Date(d.getTime() + n * 864e5);

const S = {
  meta: null, loc: {}, sel: "24", mcSel: "US", rpLoc: "US", rpSeason: "2025-26", rpH: 1,
  heroWeeks: 20, mapMetric: "trend",
  live: { target: null, subs: {}, hubList: null, cdc: {}, ok: false },
};

/* ---------------------------------------------------------------- utilities */
async function getJSON(url) { const r = await fetch(url, { cache: "no-cache" }); if (!r.ok) throw new Error(url); return r.json(); }
async function getText(url) { const r = await fetch(url, { cache: "no-cache" }); if (!r.ok) throw new Error(url); return r.text(); }
async function loadLoc(code) {
  if (!S.loc[code]) S.loc[code] = await getJSON(`data/loc/${code}.json`);
  return S.loc[code];
}
function locMeta(code) { return S.meta.locations.find(l => l.code === code); }
function locName(code) { const l = locMeta(code); return l ? (l.code === "US" ? "United States" : l.name) : code; }

/** Weekly history for a location, with any newer CDC data read live laid on top. */
function history(code) {
  const m = new Map();
  const L = S.loc[code];
  if (L) for (const [d, v] of L.history) m.set(d, v);
  const live = S.live.target && S.live.target.get(code);
  if (live) for (const [d, v] of live) m.set(d, v);
  return [...m.entries()].sort((a, b) => a[0] < b[0] ? -1 : 1).map(([d, v]) => ({ date: parseDate(d), value: v }));
}
function lastObs(code) {
  const h = history(code);
  if (h.length) return h[h.length - 1];
  const l = locMeta(code); return l && l.last_date ? { date: parseDate(l.last_date), value: l.last } : null;
}
function allRefs() {
  const s = new Set(S.meta.submissions);
  Object.keys(S.live.subs).forEach(r => s.add(r));
  return [...s].sort();
}
function versionLabel(ref) {
  const v = S.meta.versions?.[ref];
  return ["v1","v2","v3.1 Full","v3.1 Lite"].includes(v) ? v : "Version pending";
}
function latestRef() { const r = allRefs(); return r[r.length - 1]; }
/** Trio ensemble forecast {h: q7} for a location and reference date. */
function forecast(code, ref = latestRef()) {
  const L = S.loc[code];
  if (L && L.forecasts[ref] && L.forecasts[ref].ensemble) return L.forecasts[ref].ensemble;
  if (S.live.subs[ref] && S.live.subs[ref][code]) return S.live.subs[ref][code];
  const M = S.meta.forecasts[ref];
  return M && M[code] ? M[code] : null;
}
function luminance(c) { const r = d3.rgb(c); return (0.299 * r.r + 0.587 * r.g + 0.114 * r.b) / 255; }

/** Parse a hub CSV (quantile rows of wk inc flu hosp) into {ref: {loc: {h: q7}}}. */
function parseHub(text) {
  const rows = d3.csvParse(text);
  const out = {};
  const want = new Map(Q.map((q, i) => [q.toFixed(3), i]));
  for (const r of rows) {
    if (r.output_type !== "quantile" || r.target !== "wk inc flu hosp") continue;
    const i = want.get((+r.output_type_id).toFixed(3)); if (i === undefined) continue;
    const ref = r.reference_date, loc = r.location, h = +r.horizon;
    ((out[ref] ??= {})[loc] ??= {});
    (out[ref][loc][h] ??= new Array(7).fill(null))[i] = +r.value;
  }
  return out;
}

/* --------------------------------------------------------------- reveal / visibility */
const io = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting) { e.target.classList.add("in"); if (e.target._onShow) { e.target._onShow(); e.target._onShow = null; } io.unobserve(e.target); }
}), { threshold: 0.12 });
document.querySelectorAll(".reveal").forEach(el => io.observe(el));
function whenVisible(el, fn) {
  const r = el.getBoundingClientRect();
  if (r.top < innerHeight && r.bottom > 0) fn(); else { el._onShow = fn; io.observe(el); }
}

/* ---------------------------------------------------------------- tooltip */
function tipFor(container) {
  let t = container.querySelector(".tip");
  if (!t) { t = document.createElement("div"); t.className = "tip"; container.appendChild(t); }
  return {
    show(html, x, y) {
      t.innerHTML = html; t.style.opacity = 1;
      const w = t.offsetWidth, cw = container.clientWidth;
      t.style.left = Math.min(Math.max(0, x + 14), cw - w) + "px";
      t.style.top = Math.max(0, y - t.offsetHeight - 10) + "px";
    },
    hide() { t.style.opacity = 0; },
  };
}
const row = (sw, k, v) => `<div class="row"><span>${sw ? `<i class="sw" style="background:${sw}"></i>` : ""}${k}</span><span>${v}</span></div>`;

/* ---------------------------------------------------------------- fan chart */
function fanChart(el, { code, ref, weeks = 20, height = 380, cdc = null, animate = true }) {
  el.innerHTML = "";
  const W = el.clientWidth || 800, H = height, m = { t: 20, r: 18, b: 30, l: 54 };
  const fc = forecast(code, ref);
  const hist = history(code);
  if (!hist.length) { el.innerHTML = '<div class="skeleton">No data</div>'; return; }
  const refD = parseDate(ref);
  const fDates = [0, 1, 2, 3].map(h => addDays(refD, 7 * h));
  const start = weeks > 900 ? hist[0].date : addDays(refD, -7 * weeks);
  const end = addDays(refD, 21);
  const hv = hist.filter(d => d.date >= start && d.date <= end);
  const anchor = hist.filter(d => d.date < refD).slice(-1)[0];   // last obs before forecast
  const pts = fc ? [{ date: anchor.date, q: new Array(7).fill(anchor.value) }, ...fDates.map((d, h) => ({ date: d, q: fc[h] }))] : [];
  const ymax = d3.max([d3.max(hv, d => d.value), fc ? d3.max([0, 1, 2, 3], h => fc[h][HI95]) : 0, cdc ? d3.max([0, 1, 2, 3], h => cdc[h] ? cdc[h][MED] : 0) : 0]) * 1.08;
  const x = d3.scaleUtc([start, end], [m.l, W - m.r]);
  const y = d3.scaleLinear([0, ymax], [H - m.b, m.t]).nice();
  const svg = d3.select(el).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const defs = svg.append("defs");
  const clipId = "clip" + Math.random().toString(36).slice(2);
  const clipR = defs.append("clipPath").attr("id", clipId).append("rect").attr("x", m.l).attr("y", 0).attr("height", H).attr("width", animate ? 0 : W);
  svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.l - m.r)).tickFormat("")).call(g => g.select(".domain").remove());
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l - 8},0)`).call(d3.axisLeft(y).ticks(5).tickSize(0).tickFormat(d3.format("~s")));
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b + 10})`).call(d3.axisBottom(x).ticks(W < 600 ? 4 : 8).tickSize(0).tickFormat(d => weeks > 900 ? d3.utcFormat("%b %Y")(d) : fmtShort(d)));
  const g = svg.append("g").attr("clip-path", `url(#${clipId})`);
  // forecast zone
  if (fc) {
    g.append("rect").attr("x", x(anchor.date)).attr("y", m.t).attr("width", x(end) - x(anchor.date)).attr("height", H - m.b - m.t).attr("fill", "rgba(0,113,227,0.035)");
    g.append("line").attr("x1", x(anchor.date)).attr("x2", x(anchor.date)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#c7c7cc").attr("stroke-dasharray", "3 4");
    svg.append("text").attr("x", x(anchor.date) + 8).attr("y", m.t + 12).attr("fill", "#0071e3").attr("font-size", 12).attr("font-weight", 600).text("Forecast →");
    const band = (lo, hi, op) => g.append("path").datum(pts).attr("fill", `rgba(0,113,227,${op})`)
      .attr("d", d3.area().curve(d3.curveMonotoneX).x(d => x(d.date)).y0(d => y(d.q[lo])).y1(d => y(d.q[hi])));
    band(LO95, HI95, 0.12);
    if (pts[1].q[LO80] != null) band(LO80, HI80, 0.12);
    if (pts[1].q[LO50] != null) band(LO50, HI50, 0.2);
    g.append("path").datum(pts).attr("fill", "none").attr("stroke", COLORS.ensemble).attr("stroke-width", 2.5)
      .attr("d", d3.line().curve(d3.curveMonotoneX).x(d => x(d.date)).y(d => y(d.q[MED])));
    if (cdc) {
      const cp = [{ date: anchor.date, v: anchor.value }, ...fDates.map((d, h) => cdc[h] ? { date: d, v: cdc[h][MED] } : null).filter(Boolean)];
      g.append("path").datum(cp).attr("fill", "none").attr("stroke", COLORS.cdc).attr("stroke-width", 2).attr("stroke-dasharray", "5 4")
        .attr("d", d3.line().curve(d3.curveMonotoneX).x(d => x(d.date)).y(d => y(d.v)));
    }
  }
  // history
  g.append("path").datum(hv).attr("fill", "none").attr("stroke", "#1d1d1f").attr("stroke-width", 2.2).attr("stroke-linejoin", "round")
    .attr("d", d3.line().defined(d => d.value != null).curve(d3.curveMonotoneX).x(d => x(d.date)).y(d => y(d.value)));
  const afterRef = hv.filter(d => d.date >= refD);   // truth that arrived after the forecast
  g.selectAll(".truth").data(afterRef).join("circle").attr("cx", d => x(d.date)).attr("cy", d => y(d.value)).attr("r", 5)
    .attr("fill", "#fff").attr("stroke", "#1d1d1f").attr("stroke-width", 2.2);
  g.append("circle").attr("cx", x(anchor.date)).attr("cy", y(anchor.value)).attr("r", 5.5).attr("fill", "#1d1d1f").attr("stroke", "#fff").attr("stroke-width", 2);
  if (animate) clipR.transition().duration(1400).ease(d3.easeCubicInOut).attr("width", W);

  // hover
  const tip = tipFor(el);
  const cross = svg.append("line").attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#1d1d1f").attr("stroke-width", 1).attr("opacity", 0);
  const dates = [...new Set([...hv.map(d => +d.date), ...(fc ? fDates.map(d => +d) : [])])].sort((a, b) => a - b);
  svg.append("rect").attr("x", m.l).attr("y", 0).attr("width", W - m.l - m.r).attr("height", H).attr("fill", "transparent")
    .on("pointermove", ev => {
      const [px] = d3.pointer(ev); const t = +x.invert(px);
      const dt = dates.reduce((a, b) => Math.abs(b - t) < Math.abs(a - t) ? b : a);
      const D = new Date(dt); const sx = x(D);
      cross.attr("x1", sx).attr("x2", sx).attr("opacity", .25);
      let html = `<b>Week ending ${fmtLong(D)}</b>`;
      const obs = hv.find(d => +d.date === dt); if (obs && obs.value != null) html += row("#1d1d1f", "Reported", fmtN(obs.value));
      const h = fc ? fDates.findIndex(d => +d === dt) : -1;
      if (h >= 0) {
        const q = fc[h];
        html += row(COLORS.ensemble, "Trio median", fmtN(q[MED]));
        if (q[LO50] != null) html += row(null, "50% range", `${fmtN(q[LO50])}–${fmtN(q[HI50])}`);
        html += row(null, "95% range", `${fmtN(q[LO95])}–${fmtN(q[HI95])}`);
        if (cdc && cdc[h]) html += row(COLORS.cdc, "CDC ensemble", fmtN(cdc[h][MED]));
      }
      const rect = el.getBoundingClientRect(), sv = svg.node().getBoundingClientRect();
      tip.show(html, sx * sv.width / W, (ev.clientY - rect.top));
    })
    .on("pointerleave", () => { cross.attr("opacity", 0); tip.hide(); });
}

/* ---------------------------------------------------------------- hero */
function renderHero(animate = true) {
  const ref = latestRef(); const fc = forecast("US", ref); const lo = lastObs("US");
  const cdc = S.live.cdc[ref] && S.live.cdc[ref].US;
  document.getElementById("hero-cdc-key").style.display = cdc ? "" : "none";
  fanChart(document.getElementById("hero-chart"), { code: "US", ref, weeks: S.heroWeeks, height: innerWidth < 600 ? 300 : 400, cdc, animate });
  const refD = parseDate(ref);
  // the first forecast week that has not been reported yet
  let h = 0; while (h < 3 && lo && addDays(refD, 7 * h) <= lo.date) h++;
  const q = fc[h];
  document.getElementById("hc-big").textContent = "≈ " + fmtN(q[MED]);
  document.getElementById("hc-sub").innerHTML = `admissions expected in the week ending <b>${fmtLong(addDays(refD, 7 * h))}</b> · 95% range ${fmtN(q[LO95])}–${fmtN(q[HI95])}`;
  const hist = history("US"); const prev = hist[hist.length - 2];
  const chg = prev ? lo.value / prev.value - 1 : 0;
  const f3 = fc[3][MED], chg3 = f3 / lo.value - 1;
  let rising = 0, n = 0;
  for (const l of S.meta.locations) {
    if (l.code === "US") continue; const f = forecast(l.code, ref), o = lastObs(l.code);
    if (f && o) { n++; if (f[3][MED] > o.value * 1.1) rising++; }
  }
  document.getElementById("hero-stats").innerHTML = `
    <div class="stat"><div class="k">Last reported week</div><div class="v">${fmtN(lo.value)}</div><div class="s"><span class="${chg >= 0 ? "up" : "down"}">${fmtPct(chg)}</span> on the week before · ${fmtShort(lo.date)}</div></div>
    <div class="stat"><div class="k">Expected in 4 weeks</div><div class="v">${fmtN(f3)}</div><div class="s"><span class="${chg3 >= 0 ? "up" : "down"}">${fmtPct(chg3)}</span> · week ending ${fmtShort(addDays(refD, 21))}</div></div>
    <div class="stat"><div class="k">States expected to rise</div><div class="v">${rising}<span style="font-size:20px;color:var(--ink-3)"> / ${n}</span></div><div class="s">by more than 10% in 4 weeks</div></div>
    <div class="stat"><div class="k">Next forecast</div><div class="v" style="font-size:26px;padding-top:6px">${nextWednesday()}</div><div class="s">submitted to CDC by 11 PM ET</div></div>`;
  document.getElementById("status-pill").textContent = `Trio ${versionLabel(ref)} · ${fmtShort(refD)} forecast · CDC data through ${fmtShort(lo.date)}`;
}
function nextWednesday() {
  const now = new Date(); const et = new Date(now.toLocaleString("en-US", { timeZone: "America/New_York" }));
  let d = new Date(et); const add = (3 - d.getDay() + 7) % 7; d.setDate(d.getDate() + add);
  if (add === 0 && et.getHours() >= 23) d.setDate(d.getDate() + 7);
  const end = new Date("2027-05-26T23:59:00");
  if (d > end) return "Season over";
  return add === 0 && et.getHours() < 23 ? "Today" : d.toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" });
}

/* ---------------------------------------------------------------- tile map */
function mapValue(l, metric) {
  const ref = latestRef(); const f = forecast(l.code, ref); const o = lastObs(l.code);
  if (metric === "trend") { if (!f || !o || !o.value) return null; return f[3][MED] / o.value - 1; }
  if (metric === "rate") { if (!f) return null; return f[0][MED] / l.population * 1e5; }
  const s = S.meta.scores.by_location[l.code]; return s ? s.vs_cdc - 1 : null;
}
function mapScale(metric) {
  const vals = S.meta.locations.filter(l => l.code !== "US").map(l => mapValue(l, metric)).filter(v => v != null);
  if (metric === "rate") { const mx = d3.quantile(vals.sort(d3.ascending), 0.97) || 1; return { s: d3.scaleSequential([0, mx], d3.interpolateRgb("#eef5fe", "#0e3d7e")).clamp(true), lo: "0", hi: d3.format(".1f")(mx) + "+", label: "Forecast admissions per 100,000 this week", fmt: v => d3.format(".1f")(v) }; }
  if (metric === "trend") { const div = d3.scaleDiverging([-0.6, 0, 1.2], d3.piecewise(d3.interpolateRgb, ["#2370cd", "#eeeef2", "#d9443f"])).clamp(true); return { s: div, lo: "−60%", hi: "+120%", label: "Change expected over the next 4 weeks (falling → rising)", fmt: fmtPct }; }
  const div = d3.scaleDiverging([-0.25, 0, 0.25], d3.piecewise(d3.interpolateRgb, ["#1a7f37", "#eeeef2", "#b25000"])).clamp(true);
  return { s: div, lo: "25% better", hi: "25% worse", label: "Past error vs the CDC ensemble in 2023–26 (green = Trio better)", fmt: v => (v <= 0 ? "−" : "+") + Math.abs(v * 100).toFixed(0) + "%" };
}
function renderMap() {
  const el = document.getElementById("tilemap"); el.innerHTML = "";
  const sc = mapScale(S.mapMetric);
  for (const l of S.meta.locations) {
    const p = TILE[l.abbr]; if (!p) continue;
    const v = mapValue(l, S.mapMetric); const c = v == null ? "#f2f2f7" : sc.s(v);
    const t = document.createElement("div"); t.className = "tile" + (l.code === S.sel ? " sel" : "");
    t.style.gridColumn = p[0] + 1; t.style.gridRow = p[1] + 1; t.style.background = c;
    t.style.color = luminance(c) < 0.55 ? "#fff" : "#1d1d1f";
    t.innerHTML = `${l.abbr}<small>${v == null ? "" : sc.fmt(v)}</small>`;
    t.title = `${l.name}`; t.onclick = () => selectState(l.code);
    el.appendChild(t);
  }
  const stops = d3.range(0, 1.01, 0.1).map(t => sc.s(sc.s.domain()[0] + t * (sc.s.domain()[sc.s.domain().length - 1] - sc.s.domain()[0])));
  document.getElementById("map-legend").innerHTML = `<span>${sc.lo}</span><span class="ramp" style="background:linear-gradient(90deg,${stops.join(",")})"></span><span>${sc.hi}</span><span style="width:100%">${sc.label}</span>`;
}
async function selectState(code, animate = true) {
  S.sel = code; document.getElementById("loc-select").value = code;
  renderMap();
  await loadLoc(code);
  const ref = latestRef(); const f = forecast(code, ref); const o = lastObs(code); const refD = parseDate(ref);
  document.getElementById("sp-name").textContent = locName(code);
  const cdc = S.live.cdc[ref] && S.live.cdc[ref][code];
  document.getElementById("sp-kv").innerHTML = `
    <div><span>Reported · ${fmtShort(o.date)}</span><b>${fmtN(o.value)}</b></div>
    <div><span>Forecast · ${fmtShort(refD)}</span><b>${fmtN(f[0][MED])}</b></div>
    <div><span>Forecast · ${fmtShort(addDays(refD, 21))}</span><b class="${f[3][MED] >= o.value ? "up" : "down"}">${fmtN(f[3][MED])}</b></div>`;
  fanChart(document.getElementById("state-chart"), { code, ref, weeks: 16, height: 300, cdc, animate });
  const s = S.meta.scores.by_location[code];
  document.getElementById("sp-note").innerHTML = s ? `In the 2023–26 replay, Trio's error here was <b>${Math.round((1 - s.vs_baseline) * 100)}% lower</b> than the CDC baseline and ${s.vs_cdc <= 1 ? `<b>${Math.round((1 - s.vs_cdc) * 100)}% lower</b> than` : `<b>${Math.round((s.vs_cdc - 1) * 100)}% higher</b> than`} the CDC ensemble.${cdc ? " Dashed line: CDC ensemble median for the same week." : ""}` : "";
}

/* ---------------------------------------------------------------- models */
function renderModelCards() {
  const o = Object.fromEntries(S.meta.scores.overall.map(r => [r.model, r]));
  document.getElementById("model-cards").innerHTML = ["bayes", "gbm", "nn"].map(k => {
    const M = MODEL_INFO[k], r = o[k];
    return `<div class="card model-card"><span class="tag" style="background:${M.color}">${M.tech}</span><h3>${M.name}</h3><p>${M.text}</p>
      <div class="score"><span>Error vs CDC baseline</span><b>${r.rel_wis.toFixed(2)}</b></div>
      <div class="score" style="border:0;padding-top:4px;margin-top:0"><span>95% range caught the truth</span><b>${Math.round(r.cov95 * 100)}%</b></div></div>`;
  }).join("");
}
async function renderModelsChart(animate = true) {
  const code = S.mcSel; await loadLoc(code);
  document.getElementById("mc-loc").textContent = locName(code);
  const el = document.getElementById("models-chart"); el.innerHTML = "";
  const L = S.loc[code]; const ref = (() => { const rs = Object.keys(L.forecasts).sort(); return rs[rs.length - 1]; })();
  const leg = document.getElementById("models-legend");
  if (!ref) { el.innerHTML = '<div class="skeleton">Per-model forecasts appear after the next site rebuild.</div>'; leg.innerHTML = ""; return; }
  document.getElementById("models-date").textContent = fmtLong(parseDate(ref)) + " · " + versionLabel(ref);
  const F = L.forecasts[ref]; const refD = parseDate(ref);
  const hist = history(code).filter(d => d.date >= addDays(refD, -7 * 12) && d.date <= addDays(refD, 21));
  const anchor = history(code).filter(d => d.date < refD).slice(-1)[0];
  const keys = ["bayes", "gbm", "nn", "ensemble"];
  const W = el.clientWidth || 800, H = 340, m = { t: 16, r: 120, b: 30, l: 54 };
  const fD = h => addDays(refD, 7 * h);
  const ymax = d3.max([d3.max(hist, d => d.value), ...keys.map(k => d3.max([0, 1, 2, 3], h => F[k][h][HI50] ?? F[k][h][MED]))]) * 1.08;
  const x = d3.scaleUtc([addDays(refD, -7 * 12), fD(3)], [m.l, W - m.r]);
  const y = d3.scaleLinear([0, ymax], [H - m.b, m.t]).nice();
  const svg = d3.select(el).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.l - m.r)).tickFormat("")).call(g => g.select(".domain").remove());
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l - 8},0)`).call(d3.axisLeft(y).ticks(5).tickSize(0).tickFormat(d3.format("~s")));
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b + 10})`).call(d3.axisBottom(x).ticks(6).tickSize(0).tickFormat(fmtShort));
  const e = F.ensemble;
  svg.append("path").datum([{ d: anchor.date, lo: anchor.value, hi: anchor.value }, ...[0, 1, 2, 3].map(h => ({ d: fD(h), lo: e[h][LO50], hi: e[h][HI50] }))])
    .attr("fill", "rgba(0,113,227,.1)").attr("d", d3.area().curve(d3.curveMonotoneX).x(d => x(d.d)).y0(d => y(d.lo)).y1(d => y(d.hi)));
  svg.append("path").datum(hist).attr("fill", "none").attr("stroke", "#1d1d1f").attr("stroke-width", 2.2)
    .attr("d", d3.line().curve(d3.curveMonotoneX).x(d => x(d.date)).y(d => y(d.value)));
  const lab = [];
  keys.forEach((k, i) => {
    const pts = [{ d: anchor.date, v: anchor.value }, ...[0, 1, 2, 3].map(h => ({ d: fD(h), v: F[k][h][MED] }))];
    const p = svg.append("path").datum(pts).attr("fill", "none").attr("stroke", k === "ensemble" ? "#1d1d1f" : MODEL_INFO[k].color)
      .attr("stroke-width", k === "ensemble" ? 3 : 2.2).attr("stroke-dasharray", k === "ensemble" ? "6 4" : null)
      .attr("d", d3.line().curve(d3.curveMonotoneX).x(d => x(d.d)).y(d => y(d.v)));
    if (animate && k !== "ensemble") { const L2 = p.node().getTotalLength(); p.attr("stroke-dasharray", `${L2} ${L2}`).attr("stroke-dashoffset", L2).transition().delay(300 + i * 250).duration(900).attr("stroke-dashoffset", 0); }
    svg.selectAll(null).data(pts.slice(1)).join("circle").attr("cx", d => x(d.d)).attr("cy", d => y(d.v)).attr("r", 4).attr("fill", k === "ensemble" ? "#1d1d1f" : MODEL_INFO[k].color).attr("stroke", "#fff").attr("stroke-width", 1.5);
    lab.push({ k, y: y(pts[4].v), v: pts[4].v });
  });
  // direct labels, de-collided
  lab.sort((a, b) => a.y - b.y); for (let i = 1; i < lab.length; i++) if (lab[i].y - lab[i - 1].y < 16) lab[i].y = lab[i - 1].y + 16;
  svg.selectAll(".dl").data(lab).join("text").attr("x", x(fD(3)) + 10).attr("y", d => d.y + 4).attr("font-size", 12).attr("fill", "#1d1d1f")
    .attr("font-weight", d => d.k === "ensemble" ? 700 : 500).text(d => `${d.k === "ensemble" ? "Trio" : MODEL_INFO[d.k].name} ${d3.format(".3~s")(d.v)}`);
  // hover
  const tip = tipFor(el);
  svg.append("rect").attr("x", m.l).attr("width", W - m.l - m.r).attr("height", H).attr("fill", "transparent")
    .on("pointermove", ev => {
      const [px] = d3.pointer(ev); const t = x.invert(px);
      const h = d3.leastIndex([0, 1, 2, 3], h => Math.abs(fD(h) - t));
      if (Math.abs(fD(h) - t) > 4 * 864e5) { const o = hist.reduce((a, b) => Math.abs(b.date - t) < Math.abs(a.date - t) ? b : a); tip.show(`<b>${fmtLong(o.date)}</b>` + row("#1d1d1f", "Reported", fmtN(o.value)), px * el.clientWidth / W, y(o.value) * el.clientWidth / W); return; }
      let html = `<b>Week ending ${fmtLong(fD(h))}</b>`;
      keys.forEach(k => html += row(k === "ensemble" ? "#1d1d1f" : MODEL_INFO[k].color, k === "ensemble" ? "Trio (blend)" : MODEL_INFO[k].name, fmtN(F[k][h][MED])));
      tip.show(html, px * el.clientWidth / W, 40);
    }).on("pointerleave", () => tip.hide());
  leg.innerHTML = keys.map(k => `<span><i class="ln" style="border-color:${k === "ensemble" ? "#1d1d1f" : MODEL_INFO[k].color};${k === "ensemble" ? "border-top-style:dashed" : ""}"></i>${k === "ensemble" ? "Trio blend" : MODEL_INFO[k].name}</span>`).join("") + `<span><i class="sw" style="background:rgba(0,113,227,.18)"></i>Trio 50% range</span><span>Forecast of ${fmtShort(refD)}</span>`;
}

/* ---------------------------------------------------------------- scores (dark section) */
const DK = { trio: "#2997ff", cdc: "#9887ef", base: "#636366", other: "#48484a", ink: "#f5f5f7" };
const NAMES = { ensemble: "Trio ensemble", "FluSight-ensemble": "CDC ensemble (all teams)", nn: "Neural network", gbm: "Gradient boosting", bayes: "Bayesian", "FluSight-baseline": "CDC baseline" };
function renderScores() {
  const sc = S.meta.scores; const o = Object.fromEntries(sc.overall.map(r => [r.model, r]));
  document.getElementById("giant").textContent = o.ensemble.rel_wis.toFixed(2);
  document.getElementById("bs-1").textContent = fmtN(o.ensemble.n);
  document.getElementById("bs-2").textContent = Math.round((1 - o.ensemble.rel_wis) * 100) + "%";
  const vsCdc = 1 - o.ensemble.rel_wis / o["FluSight-ensemble"].rel_wis;
  document.getElementById("bs-3").textContent = Math.abs(vsCdc) < 0.02 ? "≈ CDC" : Math.round(Math.abs(vsCdc) * 100) + "%";
  document.getElementById("bs-3-label").textContent = Math.abs(vsCdc) < 0.02 ? "level with the CDC's ensemble of every team"
    : `${vsCdc > 0 ? "less" : "more"} error than the CDC's ensemble of every team, in this replay`;
  const lc = document.getElementById("limit-cov");
  if (lc) lc.textContent = `The 95% range caught the truth ${Math.round(o.ensemble.cov95 * 100)}% of the time and the 50% range ${Math.round(o.ensemble.cov50 * 100)}%, against targets of 95% and 50%. The width follows this season's record with a delay, so it is too narrow in the first weeks of a sudden surge.`;
  // bars
  const bars = document.getElementById("score-bars");
  whenVisible(bars, () => {
    const data = Object.keys(NAMES).map(k => ({ k, v: o[k].rel_wis })).sort((a, b) => a.v - b.v);
    const W = bars.clientWidth || 900, rh = 44, H = data.length * rh + 10, m = { l: Math.min(210, W * 0.38), r: 60 };
    const x = d3.scaleLinear([0, 1.05], [m.l, W - m.r]);
    const svg = d3.select(bars).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
    const gr = svg.selectAll("g").data(data).join("g").attr("transform", (d, i) => `translate(0,${i * rh + 6})`);
    gr.append("text").attr("x", m.l - 14).attr("y", 20).attr("text-anchor", "end").attr("fill", d => d.k === "ensemble" ? "#fff" : "#a1a1a6").attr("font-size", 15).attr("font-weight", d => d.k === "ensemble" ? 700 : 500).text(d => NAMES[d.k]);
    const col = d => d.k === "ensemble" ? DK.trio : d.k === "FluSight-ensemble" ? DK.cdc : d.k === "FluSight-baseline" ? DK.base : DK.other;
    gr.append("rect").attr("x", m.l).attr("y", 4).attr("height", 24).attr("rx", 6).attr("fill", col).attr("width", 0)
      .transition().delay((d, i) => i * 90).duration(1100).ease(d3.easeCubicOut).attr("width", d => x(d.v) - m.l);
    gr.append("text").attr("y", 21).attr("fill", "#f5f5f7").attr("font-size", 14).attr("font-weight", 600).attr("x", m.l + 8).attr("opacity", 0).text(d => d.v.toFixed(2))
      .transition().delay((d, i) => i * 90 + 700).duration(500).attr("opacity", 1).attr("x", d => x(d.v) + 8);
  });
  // horizon
  const hz = document.getElementById("score-horizon");
  whenVisible(hz, () => {
    const W = hz.clientWidth || 450, H = 260, m = { t: 14, r: 16, b: 30, l: 40 };
    const get = k => [0, 1, 2, 3].map(h => sc.by_horizon.find(r => r.model === k && r.horizon === h).rel_wis);
    const series = [["ensemble", DK.trio], ["FluSight-ensemble", DK.cdc], ["FluSight-baseline", DK.base]];
    const x = d3.scalePoint([0, 1, 2, 3], [m.l + 10, W - m.r - 10]); const y = d3.scaleLinear([0.5, 1.05], [H - m.b, m.t]);
    const svg = d3.select(hz).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
    svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.l - m.r)).tickFormat("")).call(g => g.select(".domain").remove());
    svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l - 6},0)`).call(d3.axisLeft(y).ticks(5).tickSize(0).tickFormat(d3.format(".1f")));
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b + 10})`).call(d3.axisBottom(x).tickSize(0).tickFormat(h => h === 0 ? "This week" : `+${h} wk`));
    const tip = tipFor(hz);
    series.forEach(([k, c], i) => {
      const v = get(k);
      const p = svg.append("path").datum(v).attr("fill", "none").attr("stroke", c).attr("stroke-width", 2.5).attr("d", d3.line().x((d, h) => x(h)).y(d => y(d)));
      const L2 = p.node().getTotalLength(); p.attr("stroke-dasharray", `${L2} ${L2}`).attr("stroke-dashoffset", L2).transition().delay(i * 200).duration(1000).attr("stroke-dashoffset", 0);
      svg.selectAll(null).data(v).join("circle").attr("cx", (d, h) => x(h)).attr("cy", d => y(d)).attr("r", 5).attr("fill", c).attr("stroke", "#1c1c1e").attr("stroke-width", 2)
        .on("pointerenter", (ev, d) => { const h = v.indexOf(d); tip.show(`<b>${h === 0 ? "This week" : `${h} week${h > 1 ? "s" : ""} ahead`}</b>` + series.map(([kk, cc]) => row(cc, NAMES[kk].replace(" (all teams)", ""), get(kk)[h].toFixed(2))).join(""), x(h) * hz.clientWidth / W, y(d) * hz.clientWidth / W); })
        .on("pointerleave", () => tip.hide());
    });
  });
  // coverage
  const cv = document.getElementById("score-coverage");
  whenVisible(cv, () => {
    const models = ["ensemble", "nn", "gbm", "bayes", "FluSight-ensemble", "FluSight-baseline"];
    const W = cv.clientWidth || 450, rh = 36, H = models.length * rh + 40, m = { l: 130, r: 16, t: 8 };
    const x = d3.scaleLinear([0.2, 1], [m.l, W - m.r]);
    const svg = d3.select(cv).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
    [0.5, 0.95].forEach(t => {
      svg.append("line").attr("x1", x(t)).attr("x2", x(t)).attr("y1", m.t).attr("y2", H - 26).attr("stroke", "#8e8e93").attr("stroke-dasharray", "3 4");
      svg.append("text").attr("x", x(t)).attr("y", H - 8).attr("text-anchor", "middle").attr("fill", "#8e8e93").attr("font-size", 11.5).text(`${t * 100}% target`);
    });
    const g = svg.selectAll("g.r").data(models).join("g").attr("transform", (d, i) => `translate(0,${m.t + i * rh})`);
    g.append("text").attr("x", m.l - 12).attr("y", 18).attr("text-anchor", "end").attr("font-size", 13).attr("fill", d => d === "ensemble" ? "#fff" : "#a1a1a6").attr("font-weight", d => d === "ensemble" ? 700 : 500).text(d => NAMES[d].replace(" (all teams)", ""));
    const col = d => d === "ensemble" ? DK.trio : d === "FluSight-ensemble" ? DK.cdc : "#8e8e93";
    g.append("line").attr("y1", 14).attr("y2", 14).attr("x1", d => x(o[d].cov50)).attr("x2", d => x(o[d].cov95)).attr("stroke", "#3a3a3c").attr("stroke-width", 2);
    ["cov50", "cov95"].forEach(k => g.append("circle").attr("cy", 14).attr("r", 7).attr("fill", col).attr("stroke", "#1c1c1e").attr("stroke-width", 2).attr("cx", x(0.2))
      .transition().duration(1000).delay((d, i) => i * 80).attr("cx", d => x(o[d][k])));
    g.append("text").attr("y", 4).attr("font-size", 10.5).attr("fill", "#8e8e93").attr("text-anchor", "middle").attr("x", d => x(o[d].cov50)).text(d => Math.round(o[d].cov50 * 100) + "%");
    g.append("text").attr("y", 4).attr("font-size", 10.5).attr("fill", "#8e8e93").attr("text-anchor", "middle").attr("x", d => x(o[d].cov95)).text(d => Math.round(o[d].cov95 * 100) + "%");
  });
  // season
  const ss = document.getElementById("score-season");
  whenVisible(ss, () => {
    const seasons = ["2023-24", "2024-25", "2025-26"], ks = [["ensemble", DK.trio], ["FluSight-ensemble", DK.cdc], ["FluSight-baseline", DK.base]];
    const W = ss.clientWidth || 900, H = 240, m = { t: 20, r: 10, b: 30, l: 40 };
    const x0 = d3.scaleBand(seasons, [m.l, W - m.r]).padding(0.3); const x1 = d3.scaleBand(ks.map(k => k[0]), [0, x0.bandwidth()]).padding(0.12);
    const y = d3.scaleLinear([0, 1.1], [H - m.b, m.t]);
    const svg = d3.select(ss).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
    svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.l - m.r)).tickFormat("")).call(g => g.select(".domain").remove());
    svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l - 6},0)`).call(d3.axisLeft(y).ticks(5).tickSize(0).tickFormat(d3.format(".1f")));
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b + 10})`).call(d3.axisBottom(x0).tickSize(0).tickFormat(s => s.replace("-", "–")));
    const g = svg.selectAll("g.s").data(seasons).join("g").attr("transform", s => `translate(${x0(s)},0)`);
    g.selectAll("rect").data(s => ks.map(([k, c]) => ({ s, k, c, v: sc.by_season.find(r => r.season === s && r.model === k).rel_wis }))).join("rect")
      .attr("x", d => x1(d.k)).attr("width", x1.bandwidth()).attr("y", y(0)).attr("height", 0).attr("rx", 5).attr("fill", d => d.c)
      .transition().duration(1000).delay((d, i) => i * 120).attr("y", d => y(d.v)).attr("height", d => y(0) - y(d.v));
    g.selectAll("text.v").data(s => ks.map(([k]) => ({ k, v: sc.by_season.find(r => r.season === s && r.model === k).rel_wis }))).join("text")
      .attr("x", d => x1(d.k) + x1.bandwidth() / 2).attr("y", d => y(d.v) - 6).attr("text-anchor", "middle").attr("font-size", W < 500 ? 9 : 12).attr("fill", "#f5f5f7").text(d => d.v.toFixed(2));
  });
}

/* ---------------------------------------------------------------- replay */
async function renderReplay(animate = true) {
  const code = S.rpLoc; await loadLoc(code); const L = S.loc[code];
  const el = document.getElementById("replay-chart"); el.innerHTML = "";
  const y0 = +S.rpSeason.slice(0, 4); const start = new Date(Date.UTC(y0, 8, 25)), end = new Date(Date.UTC(y0 + 1, 5, 7));
  const h = S.rpH;
  const pts = Object.entries(L.replay).map(([r, q]) => ({ ref: parseDate(r), d: addDays(parseDate(r), 7 * h), q: q[h] }))
    .filter(p => p.q && p.d >= start && p.d <= end).sort((a, b) => a.d - b.d);
  const cdc = Object.entries(L.replay_cdc).map(([r, q]) => ({ d: addDays(parseDate(r), 7 * h), v: q[h] ? q[h][MED] : null }))
    .filter(p => p.v != null && p.d >= start && p.d <= end).sort((a, b) => a.d - b.d);
  const truth = history(code).filter(d => d.date >= start && d.date <= end);
  if (!pts.length) { el.innerHTML = '<div class="skeleton">No replay for this season.</div>'; return; }
  const W = el.clientWidth || 1000, H = innerWidth < 600 ? 300 : 420, m = { t: 16, r: 16, b: 30, l: 54 };
  const x = d3.scaleUtc([start, end], [m.l, W - m.r]);
  const y = d3.scaleLinear([0, d3.max([d3.max(truth, d => d.value), d3.max(pts, p => p.q[HI95])]) * 1.05], [H - m.b, m.t]).nice();
  const svg = d3.select(el).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.l - m.r)).tickFormat("")).call(g => g.select(".domain").remove());
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l - 8},0)`).call(d3.axisLeft(y).ticks(5).tickSize(0).tickFormat(d3.format("~s")));
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b + 10})`).call(d3.axisBottom(x).ticks(8).tickSize(0).tickFormat(d3.utcFormat("%b")));
  const clipId = "rc" + Math.random().toString(36).slice(2);
  const cr = svg.append("defs").append("clipPath").attr("id", clipId).append("rect").attr("x", 0).attr("y", 0).attr("height", H).attr("width", animate ? m.l : W);
  const g = svg.append("g").attr("clip-path", `url(#${clipId})`);
  const area = (lo, hi) => d3.area().curve(d3.curveMonotoneX).x(p => x(p.d)).y0(p => y(p.q[lo])).y1(p => y(p.q[hi]));
  g.append("path").datum(pts).attr("fill", "rgba(0,113,227,.12)").attr("d", area(LO95, HI95));
  g.append("path").datum(pts).attr("fill", "rgba(0,113,227,.18)").attr("d", area(LO50, HI50));
  g.append("path").datum(cdc).attr("fill", "none").attr("stroke", COLORS.cdc).attr("stroke-width", 1.8).attr("stroke-dasharray", "5 4").attr("d", d3.line().curve(d3.curveMonotoneX).x(p => x(p.d)).y(p => y(p.v)));
  g.append("path").datum(pts).attr("fill", "none").attr("stroke", COLORS.ensemble).attr("stroke-width", 2.4).attr("d", d3.line().curve(d3.curveMonotoneX).x(p => x(p.d)).y(p => y(p.q[MED])));
  g.append("path").datum(truth).attr("fill", "none").attr("stroke", "#1d1d1f").attr("stroke-width", 2.2).attr("d", d3.line().defined(d => d.value != null).curve(d3.curveMonotoneX).x(d => x(d.date)).y(d => y(d.value)));
  if (animate) cr.transition().duration(1600).ease(d3.easeCubicInOut).attr("width", W);
  // hover
  const tip = tipFor(el); const cross = svg.append("line").attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#1d1d1f").attr("opacity", 0);
  svg.append("rect").attr("x", m.l).attr("width", W - m.l - m.r).attr("height", H).attr("fill", "transparent")
    .on("pointermove", ev => {
      const [px] = d3.pointer(ev); const t = x.invert(px);
      const p = pts.reduce((a, b) => Math.abs(b.d - t) < Math.abs(a.d - t) ? b : a);
      const tr = truth.find(d => +d.date === +p.d); const c = cdc.find(d => +d.d === +p.d);
      cross.attr("x1", x(p.d)).attr("x2", x(p.d)).attr("opacity", .2);
      let html = `<b>Week ending ${fmtLong(p.d)}</b><div style="color:var(--ink-2);font-size:12px">forecast made ${fmtShort(addDays(p.ref, -4))}, ${h + 1} wk${h ? "s" : ""} before the data</div>`;
      if (tr) html += row("#1d1d1f", "Reported", fmtN(tr.value));
      html += row(COLORS.ensemble, "Trio median", fmtN(p.q[MED])) + row(null, "95% range", `${fmtN(p.q[LO95])}–${fmtN(p.q[HI95])}`);
      if (c) html += row(COLORS.cdc, "CDC ensemble", fmtN(c.v));
      tip.show(html, x(p.d) * el.clientWidth / W, (ev.clientY - el.getBoundingClientRect().top));
    }).on("pointerleave", () => { cross.attr("opacity", 0); tip.hide(); });
  // in-range count
  let n = 0, in95 = 0, in50 = 0;
  for (const p of pts) { const tr = truth.find(d => +d.date === +p.d); if (!tr || tr.value == null) continue; n++; if (tr.value >= p.q[LO95] && tr.value <= p.q[HI95]) in95++; if (tr.value >= p.q[LO50] && tr.value <= p.q[HI50]) in50++; }
  document.getElementById("rp-note").innerHTML = n ? `${locName(code)}, ${S.rpSeason.replace("-", "–")}: the reported number landed inside Trio's 95% range in <b>${in95} of ${n}</b> weeks, and inside the 50% range in <b>${in50}</b>. Forecasts are shown as they were made, from data available at the time.` : "";
}

/* ---------------------------------------------------------------- live record */
function renderLive() {
  const refs = allRefs(); const hub = S.live.hubList;
  let n = 0, in95 = 0, in50 = 0, rows = "";
  for (const ref of refs) {
    const refD = parseDate(ref); let locs = 0, scoredH = new Set();
    for (const l of S.meta.locations) {
      const f = forecast(l.code, ref); if (!f) continue; locs++;
      const hm = new Map(history(l.code).map(d => [+d.date, d.value]));
      for (let h = 0; h < 4; h++) {
        const t = hm.get(+addDays(refD, 7 * h)); if (t == null || !f[h]) continue;
        n++; scoredH.add(h);
        if (t >= f[h][LO95] && t <= f[h][HI95]) in95++;
        if (f[h][LO50] != null && t >= f[h][LO50] && t <= f[h][HI50]) in50++;
      }
    }
    const onHub = hub ? hub.includes(ref) : null;
    const status = onHub === true ? '<span class="badge ok">Merged on CDC hub</span>' : onHub === false ? '<span class="badge">Submitted</span>' : '<span class="badge">Submitted</span>';
    rows = `<tr><td>${fmtLong(refD)}<br><small>${versionLabel(ref)}</small></td><td>${locs}</td><td>${scoredH.size} of 4 ${scoredH.size ? "" : '<span class="badge wait">awaiting CDC data</span>'}</td><td>${status}</td></tr>` + rows;
  }
  document.getElementById("subs-body").innerHTML = rows;
  document.getElementById("live-grid").innerHTML = `
    <div class="card"><span>Weekly forecasts submitted</span><b>${refs.length}</b><span>${fmtN(refs.length * 53 * 4)} location-weeks forecast</span></div>
    <div class="card"><span>Forecasts scored so far</span><b>${fmtN(n)}</b><span>${n ? "as new CDC data arrives" : `first results when the CDC posts data on ${nextWednesday()}`}</span></div>
    <div class="card"><span>Truth inside the 95% range</span><b>${n ? Math.round(in95 / n * 100) + "%" : "—"}</b><span>${n ? `inside the 50% range: ${Math.round(in50 / n * 100)}% · target 95% / 50%` : "target: 95%"}</span></div>`;
  document.getElementById("live-note").textContent = S.live.ok
    ? `Read live from the CDC FluSight hub just now. Scores use the latest reported numbers, which the CDC may still revise.`
    : `Could not reach the CDC hub from this browser just now; showing the data saved with the site.`;
}

/* ---------------------------------------------------------------- CDC ranking */
const ordinal = n => { const s = ["th", "st", "nd", "rd"], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); };
/** Trio's place in the CDC's own season table (data/cdc_rank.json, refreshed weekly by scripts/fetch_rank.py). */
async function renderRank() {
  let R; try { R = await getJSON("data/cdc_rank.json"); } catch (e) { return; }
  const s = R && R.season; if (!s || !s.rank || !s.models) return;
  const when = fmtLong(parseDate(R.report_date));
  const pill = document.getElementById("rank-pill");
  pill.innerHTML = `CDC scoreboard <span class="sep">·</span> <b>${ordinal(s.rank)}</b> of ${s.models} models <span class="chev">›</span>`;
  pill.hidden = false;

  document.getElementById("rank-n").textContent = s.rank;
  document.getElementById("rank-of").textContent = `of ${s.models} models`;
  const hist = (R.history || []).filter(h => h.report_date < R.report_date);
  const prev = hist[hist.length - 1];
  const delta = document.getElementById("rank-delta");
  if (!prev) delta.innerHTML = `<span class="badge wait">First week on the scoreboard</span>`;
  else {
    const d = prev.rank - s.rank, since = `since the ${fmtShort(parseDate(prev.report_date))} report`;
    delta.innerHTML = d > 0 ? `<span class="badge ok">▲ Up ${d} place${d > 1 ? "s" : ""} ${since}</span>`
      : d < 0 ? `<span class="badge down">▼ Down ${-d} place${d < -1 ? "s" : ""} ${since}</span>`
      : `<span class="badge wait">Unchanged ${since}</span>`;
  }

  const f2 = d3.format(".2f"), kpis = [];
  if (s.rel_wis != null) {
    const p = Math.round(Math.abs(1 - s.rel_wis) * 100);
    kpis.push(["Error vs the CDC baseline", f2(s.rel_wis), `${p}% ${s.rel_wis <= 1 ? "less" : "more"} error than the baseline (1.00)`]);
  }
  if (s.ensemble && s.ensemble.rel_wis != null)
    kpis.push(["CDC ensemble of every team", f2(s.ensemble.rel_wis), s.best && s.best.rel_wis != null ? `best single entry: ${f2(s.best.rel_wis)}` : "same scale, lower is better"]);
  if (s.weeks_scored && s.weeks_total)
    kpis.push(["Season weeks counted", `${s.weeks_scored} of ${s.weeks_total}`, "a new week is added every Friday"]);
  document.getElementById("rank-kpis").innerHTML = kpis.map(([k, v, n]) => `<div><span>${k}</span><b>${v}</b><span>${n}</span></div>`).join("");

  // position strip: 1st on the left, last on the right
  const pos = r => (s.models > 1 ? (r - 1) / (s.models - 1) * 100 : 50);
  const marks = [["trio", "Trio", s.rank]];
  if (s.ensemble) marks.push(["ens", "CDC ensemble", s.ensemble.rank]);
  if (s.baseline) marks.push(["base", "CDC baseline", s.baseline.rank]);
  const p = pos(s.rank), side = p < 10 ? " l" : p > 90 ? " r" : "";
  const strip = document.getElementById("rank-strip");
  strip.setAttribute("role", "img");
  strip.setAttribute("aria-label", marks.map(([, n, r]) => `${n} is ${ordinal(r)}`).join(", ") + ` of ${s.models} models.`);
  strip.innerHTML = `
    <div class="rank-axis"><span>1st</span>
      <div class="rank-track">
        ${marks.slice().reverse().map(([c, n, r]) => `<span class="rank-mark ${c}" style="left:${pos(r).toFixed(2)}%" title="${n}: ${ordinal(r)} of ${s.models}"></span>`).join("")}
        <span class="rank-flag${side}" style="left:${p.toFixed(2)}%">Trio · ${ordinal(s.rank)}</span>
      </div><span>${ordinal(s.models)}</span></div>
    <div class="rank-legend">${marks.map(([c, n, r]) => `<span><i class="${c}"></i>${n} <b>${ordinal(r)}</b></span>`).join("")}</div>`;

  const weeks = s.epiweeks ? `, covering season weeks ${s.epiweeks[0]}–${s.epiweeks[1]}` : "";
  const early = s.weeks_scored && s.weeks_total && s.weeks_scored < s.weeks_total
    ? ` Trio has ${s.weeks_scored} of the season's ${s.weeks_total} weeks counted so far, so its position will move as more weeks are scored.` : "";
  document.getElementById("rank-note").innerHTML = `From the CDC FluSight team's evaluation report of ${when}${weeks}. Every model is ordered by its forecast error (weighted interval score) relative to the CDC baseline; lower is better.${early} <a href="${R.reports_url}">CDC reports</a>`;
  document.getElementById("rank-wrap").hidden = false;
}

/* ---------------------------------------------------------------- live fetch */
async function fetchLive() {
  const jobs = [];
  jobs.push(getText(HUB_RAW + "target-data/target-hospital-admissions.csv").then(t => {
    const m = new Map();
    for (const r of d3.csvParse(t)) { if (!m.has(r.location)) m.set(r.location, []); m.get(r.location).push([r.date, +r.value]); }
    S.live.target = m; S.live.ok = true;
  }).catch(() => {}));
  jobs.push(getJSON(HUB_API + "model-output/" + TEAM).then(async list => {
    S.live.hubList = list.filter(f => f.name.endsWith(".csv")).map(f => f.name.slice(0, 10));
    const newer = S.live.hubList.filter(r => !S.meta.submissions.includes(r));
    for (const r of newer) Object.assign(S.live.subs, parseHub(await getText(`${HUB_RAW}model-output/${TEAM}/${r}-${TEAM}.csv`)));
  }).catch(() => {}));
  await Promise.all(jobs);
  const ref = latestRef();
  try { Object.assign(S.live.cdc, parseHub(await getText(`${HUB_RAW}model-output/FluSight-ensemble/${ref}-FluSight-ensemble.csv`))); } catch (e) {}
}

/* A local comparison never changes the live forecast, scores, or submission record. */
function parsePreview(text) {
  const rows = d3.csvParse(text.replace(/^\uFEFF/, ""));
  const ref = rows[0]?.reference_date, dt = ref && parseDate(ref);
  if (!dt || dt.getUTCDay() !== 6 || fmtDate(dt) !== ref) throw Error("Expected a Saturday reference date.");
  const wide = rows.columns.includes("q0.5");
  const labels = new Map([["Trio-v3.1-shadow", "v3.1 Full"], ["Trio-v3.1-lite", "v3.1 Lite"],
    ["trio_v31", "v3.1 Full"], ["trio_v31_lite", "v3.1 Lite"]]);
  const models = [...new Set(rows.map(r => r.model).filter(m => labels.has(m)))];
  if (models.length > 1 || (rows.columns.includes("model") && !models.length))
    throw Error("Choose a single Trio v3.1 Full or Lite result.");
  const levels = [.01, .025, ...d3.range(1, 20).map(i => i / 20), .975, .99];
  const codes = new Set(S.meta.locations.map(l => l.code));
  function extract(model) {
    const grid = new Map();
    for (const r of rows) {
      if (r.model !== model) continue;
      const h = Number(r.horizon), loc = r.location;
      if (!codes.has(loc) || !/^[0-3]$/.test(r.horizon) || r.reference_date !== ref ||
          (wide ? r.week_ending : r.target_end_date) !== fmtDate(addDays(dt, 7*h)) ||
          (wide ? r.mode !== "SHADOW_ONLY" : r.target !== "wk inc flu hosp" || r.output_type !== "quantile"))
        throw Error("Check the target, locations and dates in the CSV.");
      const id = loc + "-" + h;
      if (!grid.has(id)) grid.set(id, Array(23).fill(null));
      const q = grid.get(id);
      function add(i, v) {
        if (i < 0 || q[i] !== null || !/^\d+$/.test(v) || !Number.isSafeInteger(+v)) throw Error("Invalid or repeated quantile.");
        q[i] = +v;
      }
      if (wide) levels.forEach((v,i) => add(i,r["q"+v]));
      else add(levels.indexOf(+r.output_type_id), r.value);
    }
    if (grid.size !== codes.size * 4 || [...grid.values()].some(a => a.some((v,i) => v == null || (i && v < a[i-1]))))
      throw Error("Expected 53 locations, 4 horizons and 23 ordered quantiles.");
    return grid;
  }
  const model = models[0];
  return { ref, label: labels.get(model) || "Local CSV", grid: extract(model),
    control: rows.some(r => r.model === "ensemble") ? extract("ensemble") : null };
}

function setupPreview() {
  const byId = id => document.getElementById(id);
  const file = byId("run-file"), preview = byId("preview"), clear = byId("clear-run");
  const msg = byId("preview-msg"), help = msg.textContent, loc = byId("preview-loc");
  let run = null, pending = 0;
  fillSelect("preview-loc", "US");
  function show() {
    if (!run) return;
    const saved = S.meta.forecasts[run.ref]?.[loc.value];
    const comparison = run.control ? "v2 control" : "Saved " + versionLabel(run.ref);
    msg.textContent = run.label + " · " + fmtLong(parseDate(run.ref)) + " · Local preview only";
    const cards = [0,1,2,3].map(h => {
      const key = loc.value + "-" + h, q = run.grid.get(key);
      const base = run.control ? run.control.get(key)[11] : saved?.[h]?.[MED];
      const card = document.createElement("div");
      const detail = base == null ? "No matching saved week" : comparison + " · " + fmtN(base);
      for (const [tag, str] of [["span", fmtLong(addDays(parseDate(run.ref),7*h))], ["b", fmtN(q[11])],
           ["span", "95% range " + fmtN(q[1]) + "–" + fmtN(q[21])], ["small", detail]]) {
        const node = document.createElement(tag); node.textContent = str; card.append(node);
      }
      return card;
    });
    byId("preview-grid").replaceChildren(...cards);
    preview.hidden = clear.hidden = false;
  }
  function reset() {
    pending++; run = null; file.value = ""; msg.textContent = help;
    byId("preview-grid").replaceChildren(); preview.hidden = clear.hidden = true;
  }
  byId("choose-run").onclick = () => file.click();
  clear.onclick = reset;
  loc.onchange = show;
  file.onchange = async () => {
    const f = file.files[0]; if (!f) return;
    reset(); const token = pending;
    try {
      if (f.size > 5000000) throw Error("Choose a weekly CSV smaller than 5 MB.");
      const text = await f.text(); if (token !== pending) return;
      run = parsePreview(text); show();
    } catch (e) { if (token === pending) msg.textContent = "Could not open the forecast. " + e.message; }
  };
}

/* ---------------------------------------------------------------- wiring */
function seg(id, attr, fn) {
  const el = document.getElementById(id);
  el.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    el.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); fn(b.dataset[attr]);
  });
}
function fillSelect(id, val) {
  const s = document.getElementById(id);
  const locs = [...S.meta.locations].sort((a, b) => a.code === "US" ? -1 : b.code === "US" ? 1 : a.name.localeCompare(b.name));
  s.innerHTML = locs.map(l => `<option value="${l.code}">${l.code === "US" ? "United States" : l.name}</option>`).join("");
  s.value = val;
}
function renderAll(animate = false) {
  renderHero(animate); renderMap(); selectState(S.sel, animate); renderModelsChart(animate); renderReplay(animate); renderLive();
}

(async function init() {
  S.meta = await getJSON("data/meta.json");
  document.getElementById("build-info").textContent = `Site data built ${S.meta.built}; CDC data and new submissions are read live from the FluSight hub on each visit.`;
  setupPreview();
  await loadLoc("US");
  fillSelect("loc-select", S.sel); fillSelect("mc-select", S.mcSel); fillSelect("rp-loc", S.rpLoc);
  renderHero(true); renderMap(); renderModelCards(); renderScores(); renderLive(); renderRank();
  whenVisible(document.getElementById("state-panel"), () => selectState(S.sel, true));
  whenVisible(document.getElementById("models-chart"), () => renderModelsChart(true));
  whenVisible(document.getElementById("replay-chart"), () => renderReplay(true));

  seg("hero-range", "w", w => { S.heroWeeks = +w; renderHero(true); });
  seg("map-metric", "m", m => { S.mapMetric = m; renderMap(); });
  seg("rp-season", "s", s => { S.rpSeason = s; renderReplay(true); });
  seg("rp-h", "h", h => { S.rpH = +h; renderReplay(true); });
  document.getElementById("loc-select").onchange = e => selectState(e.target.value);
  document.getElementById("mc-select").onchange = e => { S.mcSel = e.target.value; renderModelsChart(true); };
  document.getElementById("rp-loc").onchange = e => { S.rpLoc = e.target.value; renderReplay(true); };
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { renderAll(false); document.querySelectorAll("#score-bars,#score-horizon,#score-coverage,#score-season").forEach(e => e.innerHTML = ""); renderScores(); }, 250); });

  await fetchLive();
  await Promise.all([S.sel, S.mcSel, S.rpLoc].map(loadLoc));
  renderHero(false); renderMap(); selectState(S.sel, false); renderLive();
})();
