// T15 measured checks for the precipitation presets (src/geometries/sphere.js: mountain-rain, rain-belt-solstice,
// sun-chasing-rain, jet-rain). Each scenario runs in its own node process (tests/precip-scenario.mjs, float64 CPU
// harness tests/precip-harness.mjs) so they run in parallel. Used by tests/sphere-demos.test.mjs (start early, await at
// the end) and by tests/precip-demos.test.mjs (standalone).
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const run = (args) => new Promise((resolve, reject) => {
  const p = spawn(process.execPath, [join(here, 'precip-scenario.mjs'), ...args], { stdio: ['ignore', 'pipe', 'inherit'] });
  let out = ''; p.stdout.on('data', (d) => (out += d));
  p.on('close', (code) => (code === 0 ? resolve(JSON.parse(out.trim().split('\n').pop())) : reject(new Error(`scenario ${args.join(' ')} exited ${code}`))));
});

export function startPrecip(quick) {
  const q = quick ? ['--quick'] : [];
  const names = ['mountain', 'belt-solstice', 'belt-equinox', 'sun-slow', 'sun-slow-uncoupled', 'sun-static', 'sun-static-uncoupled', 'jet', 'jet-lambda'];
  const jobs = names.map((n) => [n, run([n, ...q])]);
  if (!quick) jobs.push(['mountain-T63', run(['mountain', '--res', 'T63'])], ['jet-T63', run(['jet', '--res', 'T63'])]);
  return Promise.all(jobs.map(async ([n, p]) => [n, await p])).then(Object.fromEntries);
}

// Preset parameters the scenarios assume (read from the source text: sphere.js imports .wgsl so it cannot be imported in node)
function presetSource(id) {
  const src = readFileSync(join(here, '../src/geometries/sphere.js'), 'utf8');
  const i = src.indexOf(`id: '${id}'`); if (i < 0) return null;
  const j = src.indexOf("\n  { id:", i); return src.slice(i, j < 0 ? i + 4000 : j);
}

export function checkPrecip(R, quick, check, info) {
  const f = (x, d = 3) => x.toFixed(d);
  // ---- source vs scenario parameters (drift guard)
  const need = {
    'mountain-rain': ["testCase: 'ws5'", "'evap-slider': 0.05", "'prec-slider': 2", "'qsat-slider': 1", "'lambda-slider': 0", 'display: 7', 'moisture: true'],
    'rain-belt-solstice': ["testCase: 'rest'", 'depth: 5000', "'evap-slider': 0.05", "mode: 'zonal-mean'", 'declination: 23.5', 'couple: true', 'display: 7'],
    'sun-chasing-rain': ["testCase: 'rest'", 'depth: 1000', "'evap-slider': 0.05", "mode: 'point-sun'", 'DeltaH: 600', 'tauRad: 1, tauDrag: 5', 'couple: true', 'diurnal: true', 'dayLength: 240', 'display: 7'],
    'jet-rain': ["testCase: 'galewsky'", "'evap-slider': 0.05", "'lambda-slider': 0", 'display: 7', 'moisture: true'],
  };
  for (const [id, parts] of Object.entries(need)) {
    const s = presetSource(id), miss = s ? parts.filter((p) => !s.includes(p)) : ['(preset missing)'];
    check(`preset ${id}: parameters match the measured scenario`, miss.length ? miss.join(' | ') : 'ok', miss.length === 0);
  }

  // ---- 1. mountain
  const mt = (m, tag) => {
    for (const d of m.days) {
      info(`${tag} day ${d.day}: rate (1e-3 q/h, 20-45N) zonal ${f(d.zonal * 1e3, 2)} | upwind ${f(d.upwind * 1e3, 2)} | mountain ${f(d.mountain * 1e3, 2)} | lee ${f(d.lee * 1e3, 2)}; ` +
        `mountain/zonal ${f(d.mountainOverZonal, 2)}, upwind/zonal ${f(d.upwindOverZonal, 2)}, lee/upwind ${f(d.leeOverUpwind, 2)}, corr(P', v') ${f(d.corrPv, 2)}`);
      check(`${tag} d${d.day}: mountain box is DRY (rate / same-latitude mean in 0.15..0.5)`, d.mountainOverZonal, d.mountainOverZonal > 0.15 && d.mountainOverZonal < 0.5);
      check(`${tag} d${d.day}: NO windward enhancement (upwind / zonal mean in 0.8..1.3)`, d.upwindOverZonal, d.upwindOverZonal > 0.8 && d.upwindOverZonal < 1.3);
      check(`${tag} d${d.day}: rain peaks on the LEE side (lee / upwind > 1.5)`, d.leeOverUpwind, d.leeOverUpwind > 1.5);
      check(`${tag} d${d.day}: rain anomaly follows the meridional wind (corr(P', v') > 0.6, 20-65N)`, d.corrPv, d.corrPv > 0.6);
    }
  };
  mt(R.mountain, 'mountain T42');
  if (R['mountain-T63']) mt(R['mountain-T63'], 'mountain T63');

  // ---- 2. seasonal belt
  {
    const s = R['belt-solstice'], e = R['belt-equinox'], thN = quick ? 0.51 : 0.62, thC = quick ? 1 : 8, thR = quick ? 1.2 : 1.4; // quick = day 9 of a 10-day-relaxation spin-up: direction only
    info(`belt day ${s.day}: solstice north share ${f(s.northShare)}, centroid(|lat|<60) ${f(s.centroid60, 1)} deg, max at ${f(s.maxLat, 1)} deg; P(60N) ${f(s.pN60 * 1e3, 1)} P(60S) ${f(s.pS60 * 1e3, 1)} P(eq) ${f(s.pEq * 1e3, 1)} (1e-3 q/h)`);
    info(`belt day ${e.day}: equinox north share ${f(e.northShare)}, centroid ${f(e.centroid60, 2)} deg, max at ${f(e.maxLat, 1)} deg (broad plateau, max not meaningful)`);
    check('equinox: rain symmetric about the equator (|north share - 0.5| < 0.01, |centroid| < 0.5 deg)', e.northShare, Math.abs(e.northShare - 0.5) < 0.01 && Math.abs(e.centroid60) < 0.5);
    check(`solstice: rain moves to the summer (north) hemisphere (north share > ${thN})`, s.northShare, s.northShare > thN);
    check(`solstice: rain-weighted latitude moves north (centroid > ${thC} deg)`, s.centroid60, s.centroid60 > thC);
    check(`solstice: summer-side rain exceeds winter-side at 60 deg (P(60N) > ${thR} P(60S))`, s.pN60 / s.pS60, s.pN60 > thR * s.pS60);
    if (!quick) check('solstice: the wettest latitude is the summer POLE region (> 70N), not a tropical band (documents the limitation)', s.maxLat, s.maxLat > 70);
  }

  // ---- 3. sun-following
  {
    const c = R['sun-slow'], u = R['sun-slow-uncoupled'], sc = R['sun-static'], su = R['sun-static-uncoupled'];
    info(`10-day day, coupled: precip-weighted longitude is ${f(c.offsetDeg, 1)} deg EAST of the subsolar point (range ${f(c.offsetMin, 1)}..${f(c.offsetMax, 1)}, ${c.samples} samples to day ${c.day}), concentration ${f(c.concentration, 2)}, day/night ${f(c.dayNightRatio, 2)}`);
    info(`10-day day, uncoupled: offset ${f(u.offsetDeg, 1)} deg, concentration ${f(u.concentration, 2)}, day/night ${f(u.dayNightRatio, 2)}`);
    info(`static sun, coupled: offset ${f(sc.offsetDeg, 1)} deg, concentration ${f(sc.concentration, 2)}, day/night ${f(sc.dayNightRatio, 2)}; uncoupled: offset ${f(su.offsetDeg, 1)}, day/night ${f(su.dayNightRatio, 2)}`);
    check('moving sun, coupled: rain trails the sun to the EAST by 50..100 deg (about 2 days)', c.offsetDeg, c.offsetDeg > 50 && c.offsetDeg < 100);
    check('moving sun, coupled: lag is steady (max - min < 15 deg)', c.offsetMax - c.offsetMin, c.offsetMax - c.offsetMin < 15);
    check('moving sun, coupled: rain strongly concentrated (resultant length > 0.6) and day side wetter (ratio > 1.6)', c.concentration, c.concentration > 0.6 && c.dayNightRatio > 1.6);
    check('moving sun: coupling matters (concentration coupled - uncoupled > 0.25)', c.concentration - u.concentration, c.concentration - u.concentration > 0.25);
    check('static sun, coupled: rain centred within 30 deg of the subsolar longitude, day side > 1.8x night side', sc.offsetDeg, Math.abs(sc.offsetDeg) < 30 && sc.dayNightRatio > 1.8);
    check('static sun, uncoupled: no day-side preference (ratio < 1.1)', su.dayNightRatio, su.dayNightRatio < 1.1);
  }

  // ---- 4. jet
  {
    const j = R.jet.series, jl = R['jet-lambda'].series, last = j.length, g = j[last - 1].eddyP / j[1].eddyP;
    info('jet eddy rain (rms of P - zonal mean, 30-65N): ' + j.map((x) => `d${x.day} ${x.eddyP.toExponential(2)}`).join(', ') + `; growth day 2 -> ${last}: x${f(g, 1)}`);
    info('jet corr(P\', v\'): ' + j.map((x) => `d${x.day} ${f(x.corrPv, 2)}`).join(', '));
    const dz = jl[last - 1].eddyZeta / j[last - 1].eddyZeta - 1;
    info(`latent heating lambda = 1500 m (slider max): eddy vorticity at day ${last} ${f(100 * dz, 2)} % vs lambda 0; eddy rain ${f(100 * (jl[last - 1].eddyP / j[last - 1].eddyP - 1), 2)} %`);
    if (R['jet-T63']) { const s = R['jet-T63'].series; info('jet T63 eddy rain: ' + s.map((x) => `d${x.day} ${x.eddyP.toExponential(2)}`).join(', ')); check('jet T63: eddy rain grows > 20x from day 2', s[s.length - 1].eddyP / s[1].eddyP, s[s.length - 1].eddyP / s[1].eddyP > 20); }
    check('jet: day 1 is dry (humidity still filling; eddy rain 0)', j[0].eddyP, j[0].eddyP === 0);
    check(`jet: eddy rain grows > 20x from day 2 to day ${last} (follows the roll-up)`, g, g > 20);
    check('jet: rain anomaly tracks the meridional wind (corr(P\', v\') > 0.7 on days 2-' + last + ')', Math.min(...j.slice(1).map((x) => x.corrPv)), j.slice(1).every((x) => x.corrPv > 0.7));
    check('jet: latent heating at the slider maximum changes eddy vorticity by < 5 % over the run (no visible effect)', dz, Math.abs(dz) < 0.05);
  }
}
