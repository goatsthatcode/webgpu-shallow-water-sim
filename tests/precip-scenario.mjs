// T15: one precipitation scenario on the CPU harness, prints one JSON line of measurements.
//   node tests/precip-scenario.mjs <name> [--quick] [--res T63]
// Names: mountain, belt-solstice, belt-equinox, sun-slow, sun-slow-uncoupled, sun-static, sun-static-uncoupled,
//        jet, jet-lambda. Parameters mirror the presets in src/geometries/sphere.js (checked by precip-demos.mjs).
import { createMoistRun, deg } from './precip-harness.mjs';

const name = process.argv[2], QUICK = process.argv.includes('--quick');
const res = process.argv.includes('--res') ? process.argv[process.argv.indexOf('--res') + 1] : 'T42';
const MOIST = { evap: 0.05, prec: 2, qsat: 1 };
const BELT = (decl) => ({ testCase: 'rest', depth: 5000, ...MOIST, lambda: 0,
  forcing: { mode: 'zonal-mean', declination: decl, subsolarLon: 180, DeltaH: 3000, tauRad: 10, tauDrag: 20, couple: true } });
const SUN = (o) => ({ testCase: 'rest', depth: 1000, ...MOIST, lambda: 0,
  forcing: { mode: 'point-sun', declination: 0, subsolarLon: 180, DeltaH: 600, tauRad: 1, tauDrag: 5, couple: true, ...o } });
const CFG = {
  mountain: { testCase: 'ws5', ...MOIST, lambda: 0 },
  'belt-solstice': BELT(23.5), 'belt-equinox': BELT(0),
  'sun-slow': SUN({ diurnal: true, dayLength: 240 }), 'sun-slow-uncoupled': SUN({ diurnal: true, dayLength: 240, couple: false }),
  'sun-static': SUN({}), 'sun-static-uncoupled': SUN({ couple: false }),
  jet: { testCase: 'galewsky', ...MOIST, lambda: 0 }, 'jet-lambda': { testCase: 'galewsky', ...MOIST, lambda: 1500 },
};
if (!CFG[name]) { console.error('unknown scenario', name); process.exit(2); }
const r = createMoistRun({ ...CFG[name], res });
const { nlat, nlon, lat, lon, w } = r;
const wrap180 = (x) => ((x + 540) % 360) - 180;
const inBand = (j, a, b) => { const p = deg(lat[j]); return p >= a && p <= b; };
const out = { name, res, quick: QUICK };

if (name === 'mountain') {
  // rate (1e-3 q per hour) in 20-45N boxes: upwind 210-250E, mountain 250-290E (centre 270E = 90W, radius 20 deg), lee 290-330E
  const boxes = { upwind: [210, 250], mountain: [250, 290], lee: [290, 330] };
  const meas = () => {
    const f = r.P, zm = r.zonal(f); let zb = 0, zn = 0; const o = {};
    for (let j = 0; j < nlat; j++) if (inBand(j, 20, 45)) { zb += zm[j]; zn++; }
    o.zonal = zb / zn;
    for (const [k, [a, b]] of Object.entries(boxes)) {
      let s = 0, n = 0;
      for (let j = 0; j < nlat; j++) if (inBand(j, 20, 45)) for (let i = 0; i < nlon; i++) { const l = ((deg(lon[i]) % 360) + 360) % 360; if (l >= a && l < b) { s += f[j * nlon + i]; n++; } }
      o[k] = s / n;
    }
    return o;
  };
  const days = res === 'T42' ? (QUICK ? [3, 5] : [3, 6, 10]) : [4];
  out.days = [];
  for (const d of days) {
    r.advance(d - r.day); const m = meas();
    const { v } = r.winds(), zP = r.zonal(r.P), zv = r.zonal(v);
    let sxy = 0, sxx = 0, syy = 0;
    for (let j = 0; j < nlat; j++) if (inBand(j, 20, 65)) for (let i = 0; i < nlon; i++) { const k = j * nlon + i, a = r.P[k] - zP[j], b = v[k] - zv[j]; sxy += a * b; sxx += a * a; syy += b * b; }
    out.days.push({ day: d, ...m, mountainOverZonal: m.mountain / m.zonal, upwindOverZonal: m.upwind / m.zonal, leeOverUpwind: m.lee / m.upwind, leeOverZonal: m.lee / m.zonal, corrPv: sxy / Math.sqrt(sxx * syy) });
  }
} else if (name.startsWith('belt')) {
  const D = QUICK ? 9 : 40, W = QUICK ? 3 : 10;
  r.advance(D - W); const a0 = Float64Array.from(r.accum); r.advance(W);
  const z = r.zonal(Float64Array.from(r.accum, (x, k) => x - a0[k])).map((x) => x / (24 * W));
  let n = 0, s = 0, c = 0, cw = 0, jm = 0;
  for (let j = 0; j < nlat; j++) { if (lat[j] > 0) n += w[j] * z[j]; else s += w[j] * z[j]; if (inBand(j, -60, 60)) { c += w[j] * z[j] * deg(lat[j]); cw += w[j] * z[j]; } if (z[j] > z[jm]) jm = j; }
  const at = (L) => z[lat.findIndex((x) => deg(x) > L)];
  Object.assign(out, { day: D, northShare: n / (n + s), centroid60: c / cw, maxLat: deg(lat[jm]), pEq: z[nlat / 2], pN60: at(60), pS60: at(-60), pN80: at(80), pS80: at(-80) });
} else if (name.startsWith('sun')) {
  const diurnal = name.includes('slow'), DL = 240, D = diurnal ? (QUICK ? 10 : 20) : (QUICK ? 8 : 15);
  const sunLon = (t) => ((180 - 360 * t / (DL * 3600)) % 360 + 360) % 360;
  const offs = [], R = [], ratio = [];
  r.advance(diurnal ? (QUICK ? 6 : 10) : D - 3);
  while (r.day < D - 1e-9) {
    r.advance(0.5);
    const sl = diurnal ? sunLon(r.s.t) : 180;
    let sx = 0, sy = 0, tot = 0, day = 0, dn = 0, nd = 0, nn = 0;
    for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) {
      const p = r.P[j * nlon + i], ww = w[j]; sx += p * ww * Math.cos(lon[i]); sy += p * ww * Math.sin(lon[i]); tot += p * ww;
      if (Math.cos(lon[i] - sl * Math.PI / 180) * Math.cos(lat[j]) > 0) { day += p; nd++; } else { dn += p; nn++; }
    }
    offs.push(wrap180(deg(Math.atan2(sy, sx)) - sl)); R.push(Math.hypot(sx, sy) / tot); ratio.push((day / nd) / (dn / nn));
  }
  const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
  Object.assign(out, { day: D, offsetDeg: mean(offs), offsetMin: Math.min(...offs), offsetMax: Math.max(...offs), concentration: mean(R), dayNightRatio: mean(ratio), samples: offs.length });
} else if (name.startsWith('jet')) {
  const S = r.sw.sht, D = QUICK ? 5 : 6;
  const eddy = (f) => { const zm = r.zonal(f); let s = 0, n = 0; for (let j = 0; j < nlat; j++) if (inBand(j, 30, 65)) for (let i = 0; i < nlon; i++) { s += (f[j * nlon + i] - zm[j]) ** 2; n++; } return Math.sqrt(s / n); };
  out.series = [];
  for (let d = 1; d <= D; d++) {
    r.advance(1);
    const { v } = r.winds(), zP = r.zonal(r.P), zv = r.zonal(v); let sxy = 0, sxx = 0, syy = 0;
    for (let j = 0; j < nlat; j++) if (inBand(j, 30, 65)) for (let i = 0; i < nlon; i++) { const k = j * nlon + i, a = r.P[k] - zP[j], b = v[k] - zv[j]; sxy += a * b; sxx += a * a; syy += b * b; }
    out.series.push({ day: d, eddyP: eddy(r.P), eddyZeta: eddy(S.synthesis(r.s.zeta)), corrPv: sxx > 0 ? sxy / Math.sqrt(sxx * syy) : 0 });
  }
}
console.log(JSON.stringify(out));
