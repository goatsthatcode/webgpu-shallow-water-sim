// Run: node tests/sphere-ic.test.mjs
// Checks the plain-JS sphere IC generator (src/geometries/sphere-ic.js, what the UI uploads)
// against the float64 CPU solver's makeIC (src/spectral/swe-sphere-cpu.js), and the block layout.
import { makeSphereIC } from '../src/geometries/sphere-ic.js';
import { createSWESphereCPU, EARTH } from '../src/spectral/swe-sphere-cpu.js';

const nlat = 64, nlon = 128, ng = nlat * nlon;
const sw = createSWESphereCPU({ T: 42, nlat, nlon });
let failed = 0;
const check = (name, err, tol) => {
  const ok = Number.isFinite(err) && err <= tol; if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(48)} ${err.toExponential(3)} (tol ${tol.toExponential(0)})`);
};
const maxd = (x, y) => { let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); return m; };
const maxabs = (x) => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); return m; };

for (const [id, caseId, opts] of [['ws2', 'ws2', {}], ['ws2-tilt', 'ws2', { alpha: Math.PI / 4 }], ['ws5', 'ws5', {}]]) {
  const cpu = sw.makeIC(caseId, opts), ic = makeSphereIC(id, { nlat, nlon });
  const f32 = (a) => Float32Array.from(a); // generator output is f32: compare at f32 precision
  const blk = (b) => ic.data.subarray(b * ng, (b + 1) * ng);
  check(`${id}: h  (rel to max|h|)`, maxd(blk(0), f32(cpu.grid.h)) / maxabs(cpu.grid.h), 1e-7);
  check(`${id}: u  (rel)`, maxd(blk(1), f32(cpu.grid.u)) / maxabs(cpu.grid.u), 1e-7);
  check(`${id}: v  (rel; v = 0 for alpha = 0)`, maxd(blk(2), f32(cpu.grid.v)) / Math.max(maxabs(cpu.grid.v), 1), 1e-7);
  check(`${id}: block 3 is zero`, maxabs(blk(3)), 0);
  check(`${id}: h_s (rel to 2000 m)`, maxd(blk(4), f32(cpu.grid.hs ?? new Float64Array(ng))) / 2000, 1e-7);
  check(`${id}: f  (rel to 2 Omega)`, maxd(blk(5), f32(sw.fGrid)) / (2 * EARTH.Omega), 1e-7);
  if (id === 'ws5') {
    // sw.fGrid is whatever makeIC last set; cross-check area mean of h against the CPU quadrature
    check('ws5: meanDepth vs CPU quadrature', Math.abs(ic.meanDepth - sw.integrate(cpu.grid.h)) / ic.meanDepth, 1e-12);
  }
}
// Bump: rest state, no topography, standard f, positive anomaly of the requested amplitude.
const b = makeSphereIC('bump', { nlat, nlon, sigma: 0.1 });
const blk = (k) => b.data.subarray(k * ng, (k + 1) * ng);
check('bump: u = v = h_s = block3 = 0', Math.max(maxabs(blk(1)), maxabs(blk(2)), maxabs(blk(3)), maxabs(blk(4))), 0);
let hmax = 0; for (const x of blk(0)) hmax = Math.max(hmax, x);
check('bump: peak anomaly ~ 300 m (grid sampled)', Math.abs(hmax - 5960 - 300) / 300, 0.05);
check('bump: f = 2 Omega sin(phi) (row 63 ~ north)', Math.abs(blk(5)[63 * nlon] / (2 * EARTH.Omega) - 1), 1e-3);
console.log(failed ? `\nFAILED (${failed})` : '\nALL PASS');
process.exit(failed ? 1 : 0);
