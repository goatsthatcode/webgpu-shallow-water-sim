// T15 CPU harness (float64): spectral SWE + radiative forcing + semi-Lagrangian moisture tracer with the same physics
// as the GPU app (src/tracer-physics.js, tracer-sl-cpu.js), so the preset descriptions in src/geometries/sphere.js can be
// measured. Order per model step (as sim.js): SWE RK4 step (+ filter + forcing), then one tracer step with the NEW winds.
// Simplifications vs the GPU: float64, the latent-heating source uses the precipitation of the previous tracer step
// (the GPU does too: P is lagged one step), q starts at 0 (the app resets dry).
import { createSWESphereCPU, EARTH, DAY } from '../src/spectral/swe-sphere-cpu.js';
import { makeSphereIC } from '../src/geometries/sphere-ic.js';
import { buildPhiEqSpec, FORCING_DEFAULTS, DEG } from '../src/spectral/forcing.js';
import { sphereGrid, sphereStep } from '../src/tracer-sl-cpu.js';
import { coupledTproxy, sphereTproxy } from '../src/tracer-physics.js';

export const RES = {
  T42: { T: 42, nlat: 64, nlon: 128, dt: 600 }, T63: { T: 63, nlat: 96, nlon: 256, dt: 400 }, T85: { T: 85, nlat: 128, nlon: 256, dt: 300 },
};
const FILTER = { K: 1 / (3 * 3600), p: 4 };

// cfg: { testCase, depth, res='T42', evap, prec, qsat, lambda (m per q), forcing: {mode, declination (deg), subsolarLon (deg),
//        DeltaH, tauRad (days), tauDrag (days), couple, diurnal, dayLength (h)} | null }
export function createMoistRun(cfg) {
  const R = RES[cfg.res ?? 'T42'], { T, nlat, nlon, dt } = R, ng = nlat * nlon, g = EARTH.g;
  const sw = createSWESphereCPU({ T, nlat, nlon, filter: FILTER });
  const G = sphereGrid(nlat, nlon);
  const ic = makeSphereIC(cfg.testCase, { nlat, nlon, T, depth: cfg.depth });
  sw.fromGrid({ h: ic.grid.h, u: ic.grid.u, v: ic.grid.v, hs: ic.grid.hs });
  sw.fGrid = Float64Array.from(ic.grid.f);
  let s = sw.fromGrid({ h: ic.grid.h, u: ic.grid.u, v: ic.grid.v, hs: ic.grid.hs }).state;
  sw.fGrid = Float64Array.from(ic.grid.f);
  const fc = cfg.forcing;
  if (fc) {
    const o = { mode: fc.mode, declination: fc.declination * DEG, subsolarLon: fc.subsolarLon * DEG, DeltaH: fc.DeltaH, g };
    sw.setForcing({ PhiEqSpec: buildPhiEqSpec({ T, nlat, nlon, ...o }), tauRad: fc.tauRad * DAY, tauDrag: fc.tauDrag * DAY,
      diurnal: fc.diurnal ? { dayLength: fc.dayLength * 3600, lon0: 0 } : undefined });
  }
  const coupled = !!(fc && fc.couple);
  const src = { k_evap: cfg.evap, k_prec: cfg.prec, q_sat: cfg.qsat, rateScale: 1 / 3600 };
  const w = sw.sht.legendre.w;
  let q = new Float64Array(ng), P = new Float64Array(ng); // precip rate per model hour (last step)
  const accum = new Float64Array(ng);
  const run = {
    sw, G, nlat, nlon, dt, T, get s() { return s; }, get q() { return q; }, get P() { return P; }, accum, meanDepth: ic.meanDepth, hs: ic.grid.hs,
    winds() { const psi = sw.sht.invLaplacian(s.zeta), chi = sw.sht.invLaplacian(s.delta); return sw.sht.synthesisUV(psi, chi); },
    step() {
      s = sw.rk4Step(s, dt);
      const { u, v } = run.winds();
      let Tcell = null;
      if (coupled) { const h = sw.heightGrid(s); Tcell = Float64Array.from(h, (x) => coupledTproxy(x, ic.meanDepth, fc.DeltaH)); }
      const diag = {};
      q = sphereStep(G, q, u, v, { dt, a: EARTH.a, sources: src, fixer: true, diag, Tcell });
      P = diag.precip;
      for (let k = 0; k < ng; k++) accum[k] += P[k] * dt / 3600;
      if (cfg.lambda) sw.setPhiSource(P, g * cfg.lambda / 3600); // used by the NEXT step (lagged)
    },
    advance(days) { const n = Math.round(days * DAY / dt); for (let i = 0; i < n; i++) run.step(); },
    get day() { return s.t / DAY; },
    // area-weighted zonal-mean profile of a field
    zonal(f) { const o = new Float64Array(nlat); for (let j = 0; j < nlat; j++) { let a = 0; for (let i = 0; i < nlon; i++) a += f[j * nlon + i]; o[j] = a / nlon; } return o; },
    area(f) { let a = 0; for (let j = 0; j < nlat; j++) { let r = 0; for (let i = 0; i < nlon; i++) r += f[j * nlon + i]; a += w[j] * r / nlon; } return a / 2; }, // w sums to 2
    lat: G.phi, lon: sw.sht.lon, w,
  };
  return run;
}
export const deg = (x) => x / DEG;
