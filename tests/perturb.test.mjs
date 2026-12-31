// T20 click-to-perturb: node unit tests of src/perturb.js (spectrum, picking) and the 'manual' test case.
// Run: node tests/perturb.test.mjs
import { perturbSpec, perturbGrid, perturbSHT, perturbRadius, pickMap, pickGlobe, greatCircle, LIMB_COS } from '../src/perturb.js';
import { project, createCamera, FOV_TAN, DEG } from '../src/camera.js';
import { makeSphereIC, TEST_CASES, CASE_DEPTH, BUMP_RADIUS_PER_SIGMA, SPHERE_EARTH } from '../src/geometries/sphere-ic.js';

let fails = 0;
const check = (name, ok, extra = '') => { if (!ok) fails++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${extra}`); };
const info = (s) => console.log(`      ${s}`);
let seed = 12345; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
const g = SPHERE_EARTH.g;

console.log('== 1. perturbation spectrum ==');
const RES = [{ T: 42, nlat: 64, nlon: 128 }, { T: 63, nlat: 96, nlon: 256 }, { T: 85, nlat: 128, nlon: 256 }];
{
  let allZero = true, worstMean = 0;
  for (const r of RES) for (const [lon, lat, sigma, amp] of [[0, 0, 0.1, 100], [180, 30, 0.1, -100], [359.9, 89, 0.2, 500], [90, -45, 0.05, 10], [10, 0, 0.03, 100]]) {
    const { spec, mean } = perturbSpec({ ...r, lon, lat, sigma, amp });
    allZero &&= spec[0] === 0 && spec[1] === 0;
    const sht = perturbSHT(r.T, r.nlat, r.nlon);
    const grid = sht.synthesis(Float64Array.from(spec, (x) => x / g));
    let m = 0; for (let j = 0; j < r.nlat; j++) { let s = 0; for (let i = 0; i < r.nlon; i++) s += grid[j * r.nlon + i]; m += sht.legendre.w[j] * s / r.nlon; }
    worstMean = Math.max(worstMean, Math.abs(m) / Math.abs(amp));
  }
  check('Phi\'_00 is exactly 0 (both floats) at T42/T63/T85, 5 places x signs x widths', allZero);
  check('area mean of the synthesised perturbation grid = 0 to roundoff (< 1e-13 x amp)', worstMean < 1e-13, `worst ${worstMean.toExponential(2)}`);
}
{
  // synthesis reproduces the Gaussian (+ the removed mean) at T42 for the widths the slider covers that T42 can resolve
  const r = RES[0], sht = perturbSHT(r.T, r.nlat, r.nlon);
  for (const [lon, lat, sigma] of [[180, 30, 0.1], [0, 0, 0.1], [75, -60, 0.1], [200, 85, 0.1], [180, 0, 0.2], [30, 45, 0.07]]) {
    const amp = 100, { spec, mean } = perturbSpec({ ...r, lon, lat, sigma, amp });
    const syn = sht.synthesis(Float64Array.from(spec, (x) => x / g));
    const ref = perturbGrid({ nlat: r.nlat, nlon: r.nlon, mu: sht.mu, lon, lat, sigma, amp });
    let e = 0; for (let k = 0; k < ref.length; k++) e = Math.max(e, Math.abs(syn[k] + mean - ref[k]));
    check(`T42 synthesis + removed mean == Gaussian, lon ${lon} lat ${lat} sigma ${sigma}`, e / amp < 1e-3, `max err ${(e / amp).toExponential(2)} x amp; removed mean ${mean.toFixed(3)} m (${(100 * mean / amp).toFixed(2)}% of amp)`);
  }
  const { spec: s3, mean: m3 } = perturbSpec({ ...r, lon: 90, lat: 20, sigma: 0.03, amp: 100 });
  const syn = sht.synthesis(Float64Array.from(s3, (x) => x / g)), ref = perturbGrid({ nlat: r.nlat, nlon: r.nlon, mu: sht.mu, lon: 90, lat: 20, sigma: 0.03, amp: 100 });
  let e = 0; for (let k = 0; k < ref.length; k++) e = Math.max(e, Math.abs(syn[k] + m3 - ref[k]));
  info(`(info) sigma 0.03 at T42 (r0 = ${(perturbRadius(0.03) * SPHERE_EARTH.a / 1e3).toFixed(0)} km, ~2 grid cells): truncation error ${(e / 100).toExponential(2)} x amp -> the narrowest widths are smoothed by the T42 truncation`);
  const { spec: sp1 } = perturbSpec({ ...r, lon: 0, lat: 0, sigma: 0.1, amp: 100 }), { spec: sp2 } = perturbSpec({ ...r, lon: 0, lat: 0, sigma: 0.1, amp: 200 });
  check('spectrum is linear in the amplitude (x2 exactly) and sign flips exactly', sp1.every((v, i) => sp2[i] === 2 * v) && perturbSpec({ ...r, lon: 0, lat: 0, sigma: 0.1, amp: -100 }).spec.every((v, i) => v === -sp1[i] || (v === 0 && sp1[i] === 0)));
  check('width law = the bump IC (r0 = BUMP_RADIUS_PER_SIGMA x sigma rad = 2 sigma)', BUMP_RADIUS_PER_SIGMA === 2 && perturbRadius(0.1) === 0.2);
  // the IC's own bump (sigma 0.1, amp 300 at lon 180 lat 30) vs perturbGrid with the same parameters
  const ic = makeSphereIC('bump', { nlat: 64, nlon: 128, sigma: 0.1 }), pg = perturbGrid({ nlat: 64, nlon: 128, mu: sht.mu, lon: 180, lat: 30, sigma: 0.1, amp: 300 });
  let d = 0; for (let k = 0; k < pg.length; k++) d = Math.max(d, Math.abs(ic.grid.h[k] - CASE_DEPTH.bump - pg[k]));
  check('perturbGrid(lon 180, lat 30, sigma 0.1, amp 300) == makeSphereIC bump anomaly (same law as the IC)', d < 1e-9, `max diff ${d.toExponential(2)} m`);
}

console.log('== 2. manual test case ==');
{
  const tc = TEST_CASES.find((c) => c.id === 'manual');
  check("'manual' is a test case labelled 'manual (click to perturb)'", !!tc && tc.label === 'manual (click to perturb)');
  const a = makeSphereIC('manual', { nlat: 64, nlon: 128, depth: 3000 }), b = makeSphereIC('rest', { nlat: 64, nlon: 128, depth: 3000 });
  check("'manual' IC == 'rest' IC bit for bit (resting rotating sphere, no terrain)", a.data.every((v, i) => Object.is(v, b.data[i])) && a.meanDepth === b.meanDepth);
  check("'manual' default depth = 5000 m, no flow, no terrain", CASE_DEPTH.manual === 5000 && Math.abs(makeSphereIC('manual', { nlat: 64, nlon: 128 }).meanDepth - 5000) < 1e-9 && !tc.terrain);
}

console.log('== 3. picking ==');
{
  // map round trip
  let worst = 0, n = 0;
  for (let k = 0; k < 2000; k++) {
    const lon = rnd() * 360, lat = rnd() * 180 - 90;
    const p = pickMap(lon / 360, (90 - lat) / 180);
    worst = Math.max(worst, Math.abs(p.lat - lat), Math.abs(((p.lon - lon + 540) % 360) - 180)); n++;
  }
  check(`map pick round trip, ${n} random (lon, lat)`, worst < 1e-9, `max err ${worst.toExponential(2)} deg`);
  const c = pickMap(0.5, 0.5), tl = pickMap(0, 0), br = pickMap(1, 1);
  check('map: centre = (180E, 0), top edge = 90N, bottom edge = 90S, left edge lon 0', c.lon === 180 && c.lat === 0 && tl.lat === 90 && tl.lon === 0 && br.lat === -90 && br.lon === 0);
  check('map: outside the canvas / NaN -> null', pickMap(-0.01, 0.5) === null && pickMap(0.5, 1.01) === null && pickMap(NaN, 0.5) === null);
  // globe round trip against the forward projection
  let tested = 0, worstG = 0, limbRej = 0, missed = 0;
  for (let k = 0; k < 6000; k++) {
    const cam = { lon: rnd() * 360 - 180, lat: rnd() * 180 - 90, roll: rnd() * 360 - 180, dist: 1.25 + rnd() * 6.5 };
    const lon = rnd() * 360 - 180, lat = rnd() * 180 - 90, aspect = 1;
    const q = project(cam, lon, lat, aspect);
    if (!q) continue;
    const u = (q.x + 1) / 2, v = (1 - q.y) / 2;
    if (u < 0 || u > 1 || v < 0 || v > 1) continue;
    const p = pickGlobe(cam, u, v, aspect);
    if (!p) { limbRej++; continue; }
    tested++;
    const d = greatCircle(p.lon * DEG, p.lat * DEG, lon * DEG, lat * DEG) / DEG;
    worstG = Math.max(worstG, d);
  }
  check(`globe pick == forward projection round trip, ${tested} random (camera lon/lat/roll/dist, point)`, tested > 800 && worstG < 1e-4, `max error ${worstG.toExponential(2)} deg of arc; ${limbRej} limb rejections`);
  // outside the disc, the limb, poles
  const cam = { lon: 40, lat: 20, roll: 0, dist: 3.2 };
  check('globe: corner pixels (outside the disc) -> null', [[0, 0], [1, 0], [0, 1], [1, 1], [0.02, 0.5], [0.5, 0.01]].every(([u, v]) => pickGlobe(cam, u, v) === null));
  check('globe: outside the canvas -> null', pickGlobe(cam, -0.1, 0.5) === null && pickGlobe(cam, 0.5, 1.2) === null);
  const rad = Math.tan(Math.asin(1 / cam.dist)) / FOV_TAN; // disc radius in NDC (vertical half-height = 1)
  const at = (f) => pickGlobe(cam, 0.5, 0.5 - f * rad / 2);
  check('globe: the limb ring (99.99% of the disc radius) -> null, 90% of the radius -> a point', at(0.9999) === null && at(0.9) !== null && at(0.5) !== null);
  const cc = pickGlobe(cam, 0.5, 0.5);
  check('globe: the centre pixel = the sub-camera point (camera lon / lat)', Math.abs(cc.lon - 40) < 1e-9 && Math.abs(cc.lat - 20) < 1e-9);
  const polar = pickGlobe({ lon: 10, lat: 90, roll: 0, dist: 3.2 }, 0.5, 0.5), polar2 = pickGlobe({ lon: 10, lat: 90, roll: 0, dist: 3.2 }, 0.5, 0.45);
  check('globe: a click on the pole is valid (lat 90, finite lon), not null', polar && Math.abs(polar.lat - 90) < 1e-9 && Number.isFinite(polar.lon) && polar2 && polar2.lat < 90);
  const southEdge = pickGlobe({ lon: 0, lat: -90, roll: 0, dist: 3.2 }, 0.5, 0.5);
  check('globe: south pole', southEdge && Math.abs(southEdge.lat + 90) < 1e-9);
  const cm = createCamera({ lon: 100, lat: -30, dist: 2 });
  const a1 = pickGlobe(cm.state, 0.3, 0.6, 1), a2 = pickGlobe({ ...cm.state }, 0.3, 0.6, 1);
  check('globe: uses the camera state object (createCamera().state) and is deterministic', a1 && a1.lon === a2.lon && a1.lat === a2.lat);
  info(`limb rejection cosine ${LIMB_COS} (clicks within ~${(Math.asin(LIMB_COS) / DEG).toFixed(0)} deg of grazing are ignored)`);
}

console.log(fails ? `\nFAIL (${fails})` : '\nALL PASS');
process.exit(fails ? 1 : 0);
