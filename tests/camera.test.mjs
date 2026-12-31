// Node test for the globe camera maths (src/camera.js): basis, ray casting, projection round trips,
// drag direction and clamping, zoom clamping, inertia, uniform layout. Run: node tests/camera.test.mjs
import {
  lonLatToVec, vecToLonLat, cameraBasis, pixelRay, rayHit, project, viewUniform, createCamera,
  FOV_TAN, DIST_MIN, DIST_MAX, wrapLon, graticuleOpacity,
} from '../src/camera.js';

let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };
const near = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol;
const dlon = (a, b) => Math.abs(wrapLon(a - b));
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// lon/lat <-> vector
for (const [lo, la] of [[0, 0], [90, 0], [-135, 40], [179.9, -60], [12, 89.5]]) {
  const r = vecToLonLat(lonLatToVec(lo, la));
  check(`lonlat round trip ${lo},${la}`, dlon(r.lon, lo) < 1e-9 && near(r.lat, la));
}
check('lon 90E is +y, north is +z', near(lonLatToVec(90, 0)[1], 1) && near(lonLatToVec(0, 90)[2], 1));

// basis: orthonormal, east right / north up at roll 0, fwd points at the centre
for (const s of [{ lon: 0, lat: 0 }, { lon: 130, lat: -40, roll: 25 }, { lon: 77, lat: 90 }, { lon: -20, lat: -90, roll: -10 }]) {
  const b = cameraBasis({ roll: 0, dist: 3, ...s });
  const ok = near(dot(b.right, b.up), 0) && near(dot(b.right, b.fwd), 0) && near(dot(b.up, b.fwd), 0)
    && near(Math.hypot(...b.right), 1) && near(Math.hypot(...b.up), 1);
  check(`basis orthonormal ${JSON.stringify(s)}`, ok);
}
{
  const b = cameraBasis({ lon: 0, lat: 0, roll: 0, dist: 3 });
  check('lon 0 lat 0: right = +y (east), up = +z (north), fwd = -x',
    near(b.right[1], 1) && near(b.up[2], 1) && near(b.fwd[0], -1));
  const r = cameraBasis({ lon: 0, lat: 0, roll: 90, dist: 3 });
  check('roll 90 turns north to the right', near(r.right[2], 1) && near(r.up[1], -1));
}

// centre ray hits exactly the look-at point, for many orientations (incl. both poles)
for (const [lo, la, roll] of [[0, 0, 0], [180, 0, 0], [-120.5, 33.3, 0], [45, 60, 30], [10, 90, 0], [10, -90, 0], [170, -75, 0]]) {
  const hit = rayHit(pixelRay({ lon: lo, lat: la, roll, dist: 2.7 }, 0, 0, 1));
  check(`centre ray hits (${lo},${la})`, hit && dlon(hit.lon, lo) < 1e-6 && near(hit.lat, la, 1e-6) || (Math.abs(la) === 90 && hit && near(Math.abs(hit.lat), 90, 1e-6)));
}
// rays past the disc miss; disc radius in NDC = tan(asin(1/D)) / FOV_TAN
{
  const D = 3.2, edge = Math.tan(Math.asin(1 / D)) / FOV_TAN;
  const cam = { lon: 20, lat: 10, roll: 0, dist: D };
  check('ray just inside the limb hits', !!rayHit(pixelRay(cam, edge * 0.999, 0, 1)));
  check('ray just outside the limb misses', !rayHit(pixelRay(cam, edge * 1.001, 0, 1)));
  check('disc radius < 1 NDC at default distance', edge < 1 && edge > 0.8, `edge=${edge.toFixed(3)}`);
  // aspect: x scales with aspect
  check('aspect scales the x extent', !!rayHit(pixelRay(cam, edge * 0.999 / 2, 0, 2)) && !rayHit(pixelRay(cam, edge * 1.001 / 2, 0, 2)));
}
// project <-> pixelRay round trip, and the horizon test
{
  const cam = { lon: 35, lat: -20, roll: 15, dist: 2.4 };
  let ok = true;
  for (const [x, y] of [[0.1, 0.2], [-0.5, 0.3], [0.4, -0.6], [0.0, 0.7]]) {
    const h = rayHit(pixelRay(cam, x, y, 1.3));
    const p = h && project(cam, h.lon, h.lat, 1.3);
    if (!h || !p || !near(p.x, x, 1e-7) || !near(p.y, y, 1e-7)) ok = false;
  }
  check('project(rayHit(ndc)) == ndc', ok);
  check('far side is not visible', project(cam, 35 + 180, 20, 1) === null);
  // orientation on screen: a point east of the centre appears to the right, north appears up
  const e = project({ lon: 0, lat: 0, roll: 0, dist: 3 }, 20, 0, 1), n = project({ lon: 0, lat: 0, roll: 0, dist: 3 }, 0, 20, 1);
  check('east right, north up on screen', e.x > 0 && near(e.y, 0, 1e-9) && n.y > 0 && near(n.x, 0, 1e-9));
}

// drag: the surface follows the pointer
{
  const c = createCamera({ lon: 0, lat: 0, dist: 3.2 });
  c.drag(100, 0, 700);
  check('drag right moves the camera west (surface east)', c.lon < 0 && near(c.lat, 0));
  const c2 = createCamera({ lon: 0, lat: 0, dist: 3.2 });
  c2.drag(0, 100, 700);
  check('drag down moves the camera north (surface down)', c2.lat > 0 && near(c2.lon, 0));
  // the point that was at the centre moves by ~ the dragged distance: check it ends up below centre
  const cam0 = { lon: 10, lat: 25, roll: 0, dist: 3.2 }, c3 = createCamera(cam0);
  const px = 60, H = 700;
  c3.drag(px, 0, H);
  const p = project({ ...c3.state }, cam0.lon, cam0.lat, 1);
  const pxMoved = p.x * (H / 2) * 1; // ndc x * half-height (aspect 1 -> half-width = half-height)
  check('surface point under the pointer moves ~ pointer distance', Math.abs(pxMoved - px) / px < 0.12, `${pxMoved.toFixed(1)} px for ${px}`);
  // roll-aware: with roll 90 a horizontal drag changes latitude
  const c4 = createCamera({ lon: 0, lat: 0, roll: 90, dist: 3.2 });
  c4.drag(100, 0, 700);
  check('roll 90: horizontal drag moves lat', Math.abs(c4.lat) > 1 && Math.abs(c4.lon) < 1e-6, `lat=${c4.lat.toFixed(2)}`);
  // clamps and wrap
  const c5 = createCamera({ lon: 170, lat: 80 });
  c5.drag(-10000, 10000, 700);
  check('lat clamps at the pole, lon wraps into [-180,180)', c5.lat === 90 && c5.lon >= -180 && c5.lon < 180);
  c5.drag(0, 100000, 700); c5.drag(0, 100000, 700);
  check('lat clamps at -90.. +90 only', c5.lat >= -90 && c5.lat <= 90);
  const c6 = createCamera({ lon: 0, lat: 89 });
  const before = c6.lon; c6.drag(5, 0, 700);
  check('horizontal drag near the pole stays finite (cos clamp)', Number.isFinite(c6.lon) && Math.abs(c6.lon - before) < 30);
}

// zoom
{
  const c = createCamera();
  const d0 = c.dist; c.zoom(0.5);
  check('zoom factor < 1 moves closer', c.dist < d0 && near(c.dist, 1 + (d0 - 1) * 0.5));
  for (let i = 0; i < 100; i++) c.zoom(0.5);
  check('zoom clamps at DIST_MIN', c.dist === DIST_MIN);
  for (let i = 0; i < 100; i++) c.zoom(2);
  check('zoom clamps at DIST_MAX', c.dist === DIST_MAX);
  c.rollBy(30); check('rollBy tilts', c.roll === 30);
  c.reset();
  check('reset restores defaults', c.lon === 0 && c.lat === 20 && c.roll === 0 && near(c.dist, 3.2));
}

// inertia and auto-rotate
{
  const c = createCamera({ lon: 0, lat: 0 });
  c.startDrag(); c.drag(50, 0, 700); c.noteDrag(-10, 0, 0.016); c.noteDrag(-12, 0, 0.016); c.noteDrag(-12, 0, 0.016);
  check('no update while dragging', c.update(0.016) === false);
  c.endDrag(0.01);
  const l0 = c.lon; let n = 0;
  while (c.update(0.016) && n < 2000) n++;
  check('inertia keeps moving west then stops', c.lon < l0 && n > 5 && n < 2000, `${n} frames, d=${(c.lon - l0).toFixed(2)} deg`);
  const d = createCamera({ lon: 0, lat: 0 }); d.startDrag(); d.noteDrag(-300, 0, 0.016); d.endDrag(0.5);
  check('release after a pause gives no throw', d.update(0.016) === false);
  const a = createCamera({ lon: 0, lat: 0 }); a.autoRotate = true;
  check('auto-rotate moves lon (west) and reports a change', a.update(1) === true && near(a.lon, -8, 1e-9));
}

// uniform layout (struct View in sphere-display.wgsl)
{
  const cam = { lon: 30, lat: 10, roll: 0, dist: 3.2 }, b = cameraBasis(cam);
  const u = viewUniform(cam, { aspect: 2, interp: true });
  check('uniform: 16 floats, basis + fov + dist + flags',
    u.length === 16 && near(u[0], b.right[0], 1e-6) && near(u[5], b.up[1], 1e-6) && near(u[7], FOV_TAN, 1e-6)
    && near(u[10], b.fwd[2], 1e-6) && near(u[11], 3.2, 1e-6) && u[12] === 1 && u[14] === 2 && u[13] > 0);
  check('uniform: terrain contour spacing in slot 15 (default 0 = off)', u[15] === 0 && viewUniform(cam, { terrain: 500 })[15] === 500);
  { const w = viewUniform(cam, { sun: { lon: 90, lat: 23.5 } }), v = lonLatToVec(90, 23.5);
    check('uniform: sun marker (T13b): 20 floats, unit vector in 16..18, flag 1 in 19; default stays 16 floats', w.length === 20 && [0, 1, 2].every(k => near(w[16 + k], v[k], 1e-6)) && w[19] === 1 && viewUniform(cam).length === 16 && Array.from(w.subarray(0, 16)).every((x, k) => x === viewUniform(cam)[k])); }
  check('graticule fainter when zoomed out', graticuleOpacity(8) < graticuleOpacity(3.2) && graticuleOpacity(3.2) < graticuleOpacity(1.25));
}

console.log(failed ? `\nFAIL (${failed})` : '\nALL PASS');
process.exit(failed ? 1 : 0);
