// Run: node tests/sht.test.mjs   (float64 CPU reference; exits non-zero on failure)
import { createSHTCPU, validateSHT } from '../src/spectral/sht-cpu.js';
import { specIndex, legendreTables } from '../src/spectral/legendre-cpu.js';

let failed = 0;
function check(name, err, tol) {
  const ok = err <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(62)} max err = ${err.toExponential(3)} (tol ${tol.toExponential(0)})`);
}
let s = 4242;
const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
const maxd = (x, y) => { let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); return m; };
const maxabs = (x) => maxd(x, new Float64Array(x.length));
function randSpec(S, scale = 1) {
  const c = new Float64Array(S.specFloats);
  for (let i = 0; i < c.length; i++) c[i] = rnd() * scale;
  for (let l = 0; l <= S.T; l++) c[2 * specIndex(S.T, l, 0) + 1] = 0; // real field: m=0 is real
  return c;
}

// validation
for (const bad of [{ T: 42, nlat: 64, nlon: 64 }, { T: 42, nlat: 60, nlon: 128 }, { T: 42, nlat: 64, nlon: 120 }]) {
  let threw = false; try { validateSHT(bad); } catch { threw = true; }
  check(`validate rejects ${JSON.stringify(bad)}`, threw ? 0 : 1, 0);
}

for (const [T, nlat, nlon] of [[42, 64, 128], [85, 128, 256], [21, 32, 64]]) {
  console.log(`\n== T=${T}, nlat=${nlat}, nlon=${nlon} ==`);
  const S = createSHTCPU({ T, nlat, nlon });

  // spec -> grid -> spec, and grid -> spec -> grid for band-limited fields
  let e1 = 0, e2 = 0;
  for (let t = 0; t < 3; t++) {
    const c = randSpec(S), g = S.synthesis(c);
    e1 = Math.max(e1, maxd(S.analysis(g), c));
    e2 = Math.max(e2, maxd(S.synthesis(S.analysis(g)), g));
  }
  check('round trip spec -> grid -> spec (random band-limited)', e1, 1e-10);
  check('round trip grid -> spec -> grid (random band-limited)', e2, 1e-10);

  // single harmonics land in the right coefficient
  const cosphi2 = (j) => 1 - S.mu[j] * S.mu[j];
  let g = new Float64Array(nlat * nlon);
  for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) g[j * nlon + i] = cosphi2(j) * Math.sin(2 * S.lon[i]);
  let c = S.analysis(g), exp = new Float64Array(S.specFloats);
  const k22 = 2 * specIndex(T, 2, 2); exp[k22 + 1] = -0.5 * Math.sqrt(8 / 15); // c_2^2 = (-i/2)/sqrt(15/8)
  check('cos^2(phi) sin(2 lambda) -> only c_2^2 = -i/2*sqrt(8/15)', maxd(c, exp), 1e-13);
  for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) g[j * nlon + i] = S.mu[j] * Math.sqrt(cosphi2(j)) * Math.cos(S.lon[i]);
  c = S.analysis(g); exp = new Float64Array(S.specFloats); exp[2 * specIndex(T, 2, 1)] = 0.5 / Math.sqrt(7.5);
  check('sin(phi)cos(phi)cos(lambda) -> only c_2^1 = 1/2/sqrt(15/2)', maxd(c, exp), 1e-13);
  // synthesis of a unit coefficient: 2 Pbar_2^1 cos(lambda)
  exp.fill(0); exp[2 * specIndex(T, 2, 1)] = 1; g = S.synthesis(exp);
  let ge = 0;
  for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) ge = Math.max(ge, Math.abs(g[j * nlon + i] - 2 * Math.sqrt(7.5) * S.mu[j] * Math.sqrt(cosphi2(j)) * Math.cos(S.lon[i])));
  check('synthesis c_2^1=1 -> 2 sqrt(15/2) mu cos(phi) cos(lambda)', ge, 1e-13);

  // solid-body rotation (a = 1 and a = Earth)
  for (const a of [1, 6.371e6]) {
    const Sa = createSHTCPU({ T, nlat, nlon, a }), u0 = 20;
    const psi = new Float64Array(Sa.specFloats), chi = new Float64Array(Sa.specFloats);
    psi[2 * specIndex(T, 1, 0)] = -a * u0 / Math.sqrt(3);
    const { u, v } = Sa.synthesisUV(psi, chi);
    let eu = 0, ev = 0;
    for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) { eu = Math.max(eu, Math.abs(u[j * nlon + i] - u0 * Sa.cosphi[j])); ev = Math.max(ev, Math.abs(v[j * nlon + i])); }
    check(`solid body (a=${a}): u = u0 cos(phi)`, eu / u0, 1e-13);
    check(`solid body (a=${a}): v = 0`, ev / u0, 1e-13);
  }
  // chi only: chi = k sqrt3 mu (l=1,m=0) -> v = k sqrt3 cos(phi)/a, u = 0
  {
    const a = 2, Sa = createSHTCPU({ T, nlat, nlon, a }), k = 3;
    const psi = new Float64Array(Sa.specFloats), chi = new Float64Array(Sa.specFloats);
    chi[2 * specIndex(T, 1, 0)] = k;
    const { u, v } = Sa.synthesisUV(psi, chi);
    let eu = 0, ev = 0;
    for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) { eu = Math.max(eu, Math.abs(u[j * nlon + i])); ev = Math.max(ev, Math.abs(v[j * nlon + i] - k * Math.sqrt(3) * Sa.cosphi[j] / a)); }
    check('chi only (l=1,m=0, a=2): u = 0', eu, 1e-13);
    check('chi only (l=1,m=0, a=2): v = sqrt3 k cos(phi)/a', ev, 1e-13);
  }

  // Laplacian eigenvalues
  {
    const a = 3, Sa = createSHTCPU({ T, nlat, nlon, a });
    const c0 = randSpec(Sa), lc = Sa.laplacian(c0);
    let le = 0;
    for (let m = 0; m <= T; m++) for (let l = m; l <= T; l++) {
      const i = 2 * specIndex(T, l, m), ev = -l * (l + 1) / (a * a);
      le = Math.max(le, Math.abs(lc[i] - ev * c0[i]), Math.abs(lc[i + 1] - ev * c0[i + 1]));
    }
    check('laplacian eigenvalue -l(l+1)/a^2 per coefficient', le, 1e-13);
    const back = Sa.invLaplacian(lc), ref = Float64Array.from(c0); ref[0] = 0; ref[1] = 0;
    check('invLaplacian(laplacian(c)) = c (l=0 zeroed)', maxd(back, ref), 1e-13);
    // eigen-relation in grid space: Y_3^2 field, lap f = -12 f
    const cc = new Float64Array(Sa.specFloats); cc[2 * specIndex(T, 3, 2)] = 1; cc[2 * specIndex(T, 3, 2) + 1] = 0.5;
    const f = Sa.synthesis(cc), lf = Sa.synthesis(Sa.laplacian(cc)); let ge2 = 0;
    for (let i = 0; i < f.length; i++) ge2 = Math.max(ge2, Math.abs(lf[i] + 12 / 9 * f[i]));
    check('grid-space lap Y_3^2 = -12/a^2 Y_3^2', ge2, 1e-13);
  }

  // psi-only flow is divergence free; chi-only flow is irrotational; zeta = lap psi
  {
    const a = 1.7, Sa = createSHTCPU({ T, nlat, nlon, a });
    const psi = randSpec(Sa), chi = randSpec(Sa), zero = new Float64Array(Sa.specFloats);
    for (const arr of [psi, chi]) { arr[0] = 0; arr[1] = 0; }
    let r = Sa.synthesisUV(psi, zero), d = Sa.analysisDivCurl(r.u, r.v);
    const { zeta } = Sa.vortDiv(psi, zero);
    check('psi-only: div(u,v) spectral = 0 (rel. to |zeta|)', maxabs(d.div) / maxabs(zeta), 1e-10);
    check('psi-only: curl(u,v) = lap psi', maxd(d.curl, zeta) / maxabs(zeta), 1e-10);
    r = Sa.synthesisUV(zero, chi); d = Sa.analysisDivCurl(r.u, r.v);
    const { delta } = Sa.vortDiv(zero, chi);
    check('chi-only: curl(u,v) = 0 (rel. to |delta|)', maxabs(d.curl) / maxabs(delta), 1e-10);
    check('chi-only: div(u,v) = lap chi', maxd(d.div, delta) / maxabs(delta), 1e-10);
    r = Sa.synthesisUV(psi, chi); d = Sa.analysisDivCurl(r.u, r.v);
    const vd = Sa.vortDiv(psi, chi);
    check('general: curl = lap psi, div = lap chi', Math.max(maxd(d.curl, vd.zeta) / maxabs(vd.zeta), maxd(d.div, vd.delta) / maxabs(vd.delta)), 1e-10);
  }
}

// independent check of u,v sign conventions / H usage: finite differences of psi, chi at the grid latitudes
{
  const T = 10, nlat = 16, nlon = 64, a = 1.3, S = createSHTCPU({ T, nlat, nlon, a });
  const psi = randSpec(S), chi = randSpec(S);
  const { u, v } = S.synthesisUV(psi, chi);
  // evaluate f(lambda, phi) directly from coefficients at arbitrary phi (tables at off-grid mu)
  const ev = (c, lam, phi, dlam = false) => {
    const { P } = legendreTables(T, Float64Array.of(Math.sin(phi)));
    let sum = 0;
    for (let m = 0; m <= T; m++) {
      const nl = T - m + 1, base = (m * (T + 1) - (m * (m - 1)) / 2);
      for (let k = 0; k < nl; k++) {
        const co = base + k, p = P[base + k]; // nlat=1 -> block at specOffset
        let re = c[2 * co], im = c[2 * co + 1];
        if (dlam) { [re, im] = [-m * im, m * re]; }
        const ang = m * lam;
        sum += (m === 0 ? 1 : 2) * p * (re * Math.cos(ang) - im * Math.sin(ang));
      }
    }
    return sum;
  };
  const h = 1e-4, d5 = (c, lam, ph) => (8 * (ev(c, lam, ph + h) - ev(c, lam, ph - h)) - (ev(c, lam, ph + 2 * h) - ev(c, lam, ph - 2 * h))) / (12 * h);
  let eu = 0, evv = 0, mag = 0;
  for (let j = 0; j < nlat; j += 3) for (let i = 0; i < nlon; i += 5) {
    const lam = S.lon[i], ph = S.phi[j], cp = Math.cos(ph);
    const ue = ev(chi, lam, ph, true) / (a * cp) - d5(psi, lam, ph) / a;
    const ve = ev(psi, lam, ph, true) / (a * cp) + d5(chi, lam, ph) / a;
    eu = Math.max(eu, Math.abs(ue - u[j * nlon + i])); evv = Math.max(evv, Math.abs(ve - v[j * nlon + i])); mag = Math.max(mag, Math.abs(ue), Math.abs(ve));
  }
  console.log(`\n== FD check T=${T}, field magnitude ~${mag.toFixed(2)} ==`);
  check('u,v vs direct (d/dlambda analytic, d/dphi 5-pt FD) formulas', Math.max(eu, evv) / mag, 1e-7);
}

console.log(failed ? `\n${failed} check(s) FAILED` : '\nall checks passed');
process.exit(failed ? 1 : 0);
