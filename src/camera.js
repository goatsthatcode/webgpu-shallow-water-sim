// Globe camera (T10): pure maths, no DOM / WebGPU, runs under node (tests/camera.test.mjs).
//
// MODEL: the camera sits on the ray through the point (lon, lat) of the unit sphere, at distance
// `dist` from the sphere's centre (radius 1), looking at the centre. World axes: x toward lon 0,
// y toward lon 90E, z toward the north pole. The image "up" is north projected on the image plane
// (so north is up), then rotated by `roll` (degrees, counter-clockwise on screen; 0 by default, the
// "tilt" of the view). East is to the right when roll = 0, as on the map.
//   - lat is CLAMPED to [-90, 90]: dragging stops at the poles, the view cannot flip upside down.
//     (A full trackball would accumulate roll; north-up is easier to read.) At lat = +-90 the image
//     orientation still follows lon, so a straight-down polar view can be spun by changing lon.
//   - dist is clamped to [DIST_MIN, DIST_MAX]; zoom scales the ALTITUDE (dist - 1) exponentially.
//   - vertical field of view is fixed (FOV_TAN = tan 20 deg), so the default distance 3.2 shows the
//     whole disc with a small margin (disc radius 0.90 of the half-height).
// Drag: "the surface follows the pointer": dragging right moves the camera west, dragging down moves it
// north, with the pixel -> angle scale taken at the disc centre (it uses the altitude, so a drag moves
// the surface about as far as the pointer at any zoom). dlon is divided by max(cos lat, MIN_COS) so a
// horizontal drag also tracks the pointer at high latitude (without blowing up at the pole).

export const DEG = Math.PI / 180;
export const FOV_TAN = Math.tan(20 * DEG);
export const DIST_MIN = 1.25, DIST_MAX = 8, DIST_DEFAULT = 3.2;
export const MIN_COS = 0.15;
export const AUTO_ROTATE_DEG_PER_S = 8;

const DEFAULT_STATE = { lon: 0, lat: 20, roll: 0, dist: DIST_DEFAULT };

export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
export const wrapLon = (lon) => ((lon + 180) % 360 + 360) % 360 - 180; // (-180, 180]... [-180, 180)

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const n = Math.hypot(...a); return [a[0] / n, a[1] / n, a[2] / n]; };

// (lon, lat) in degrees -> unit vector, and back (lon in [-180, 180)).
export function lonLatToVec(lon, lat) {
  const lo = lon * DEG, la = lat * DEG;
  return [Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la)];
}
export function vecToLonLat(v) {
  return { lon: Math.atan2(v[1], v[0]) / DEG, lat: Math.asin(clamp(v[2], -1, 1)) / DEG };
}

// Local frame at (lon, lat): radial, east, north (all unit, valid at the poles too).
export function localFrame(lon, lat) {
  const lo = lon * DEG, la = lat * DEG;
  return {
    radial: lonLatToVec(lon, lat),
    east:  [-Math.sin(lo), Math.cos(lo), 0],
    north: [-Math.sin(la) * Math.cos(lo), -Math.sin(la) * Math.sin(lo), Math.cos(la)],
  };
}

// Camera basis in world coordinates: right, up, fwd (unit; fwd = toward the centre) and dist.
export function cameraBasis({ lon, lat, roll = 0, dist }) {
  const { radial, east, north } = localFrame(lon, lat);
  const r = roll * DEG, c = Math.cos(r), s = Math.sin(r);
  const right = [0, 1, 2].map(i => east[i] * c + north[i] * s);
  const up    = [0, 1, 2].map(i => north[i] * c - east[i] * s);
  return { right, up, fwd: radial.map(x => -x), dist };
}

// Ray through normalised device coordinates (ndcX right, ndcY up, both [-1, 1]) for a canvas of the given
// aspect (w/h). Same formula as render-globe.wgsl.
export function pixelRay(cam, ndcX, ndcY, aspect) {
  const { right, up, fwd, dist } = cameraBasis(cam);
  const dir = norm([0, 1, 2].map(i => fwd[i] + ndcX * FOV_TAN * aspect * right[i] + ndcY * FOV_TAN * up[i]));
  return { origin: fwd.map(x => -x * dist), dir };
}

// Ray vs unit sphere. Returns { point, lon, lat, t } for the near hit or null for a miss.
export function rayHit({ origin, dir }) {
  const b = dot(origin, dir);
  const disc = b * b - (dot(origin, origin) - 1);
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc);
  if (t < 0) return null;
  const point = [0, 1, 2].map(i => origin[i] + t * dir[i]);
  return { point, t, ...vecToLonLat(point) };
}

// Project (lon, lat) to NDC for the camera; null when on the far side (not visible).
export function project(cam, lon, lat, aspect) {
  const { right, up, fwd, dist } = cameraBasis(cam);
  const p = lonLatToVec(lon, lat);
  const o = fwd.map(x => -x * dist);
  const d = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
  if (dot(p, o) < 1) return null; // beyond the horizon plane (points with p.o < 1 are hidden)
  const z = dot(d, fwd);
  return { x: dot(d, right) / (z * FOV_TAN * aspect), y: dot(d, up) / (z * FOV_TAN) };
}

// View uniform, 16 f32 (struct View in sphere-display.wgsl), or 20 f32 when a sun marker is given (T13b):
// sun = { lon, lat } in degrees -> slots 16..18 = unit vector of the subsolar point, slot 19 = 1 (marker on).
// The renderer pads a 16-float array with zeros (marker off), so the default uniform is unchanged.
export function viewUniform(cam, { aspect = 1, interp = false, graticule, terrain = 0, sun = null } = {}) {
  const { right, up, fwd, dist } = cameraBasis(cam);
  const out = new Float32Array(sun ? 20 : 16);
  out.set(right, 0);
  out.set(up, 4);        out[7] = FOV_TAN;
  out.set(fwd, 8);       out[11] = dist;
  out[12] = interp ? 1 : 0;
  out[13] = graticule ?? graticuleOpacity(dist);
  out[14] = aspect;
  out[15] = terrain; // terrain overlay contour spacing in m (0 = off)
  if (sun) { out.set(lonLatToVec(sun.lon, sun.lat), 16); out[19] = 1; }
  return out;
}

// Graticule opacity: 0.06 zoomed far out up to 0.15 close in (the map uses 0.12).
export function graticuleOpacity(dist) {
  const t = clamp((DIST_DEFAULT * 2 - dist) / (DIST_DEFAULT * 2 - 1.6), 0, 1);
  return 0.06 + 0.09 * t * t * (3 - 2 * t);
}

export function createCamera(initial = {}) {
  const cam = { ...DEFAULT_STATE, ...initial };
  let vlon = 0, vlat = 0;       // inertia, deg/s
  cam.autoRotate = false;
  cam.dragging = false;

  const api = {
    state: cam,
    get lon() { return cam.lon; }, get lat() { return cam.lat; },
    get roll() { return cam.roll; }, get dist() { return cam.dist; },
    get autoRotate() { return cam.autoRotate; },
    set autoRotate(v) { cam.autoRotate = !!v; },
    reset() { Object.assign(cam, DEFAULT_STATE); vlon = vlat = 0; },
    set(s) {
      if (s.lon !== undefined) cam.lon = wrapLon(s.lon);
      if (s.lat !== undefined) cam.lat = clamp(s.lat, -90, 90);
      if (s.roll !== undefined) cam.roll = s.roll;
      if (s.dist !== undefined) cam.dist = clamp(s.dist, DIST_MIN, DIST_MAX);
      vlon = vlat = 0;
    },
    basis: () => cameraBasis(cam),
    uniform: (opts) => viewUniform(cam, opts),

    // Angle (rad) of surface motion per screen pixel at the disc centre, canvas height in px.
    radPerPixel(heightPx) { return 2 * FOV_TAN * (cam.dist - 1) / heightPx; },

    // Drag by (dx, dy) screen pixels (y down); the surface follows the pointer. Returns the applied
    // (dlon, dlat) in degrees.
    drag(dx, dy, heightPx) {
      const s = api.radPerPixel(heightPx);
      const { right, up } = cameraBasis(cam);
      const { east, north } = localFrame(cam.lon, cam.lat);
      // camera displacement (tangent vector, rad) = -(surface displacement) = -dx s right + dy s up
      const m = [0, 1, 2].map(i => -dx * s * right[i] + dy * s * up[i]);
      const dlon = dot(m, east) / Math.max(Math.cos(cam.lat * DEG), MIN_COS) / DEG;
      const dlat = dot(m, north) / DEG;
      cam.lon = wrapLon(cam.lon + dlon);
      cam.lat = clamp(cam.lat + dlat, -90, 90);
      return { dlon, dlat };
    },
    // Called by the controls on every pointer move with the dt (s) since the last one: keeps a
    // smoothed angular velocity for the release inertia.
    noteDrag(dlon, dlat, dt) {
      if (dt <= 0) return;
      const a = Math.min(1, dt / 0.08);
      vlon += (dlon / dt - vlon) * a; vlat += (dlat / dt - vlat) * a;
    },
    startDrag() { cam.dragging = true; vlon = vlat = 0; },
    // `idle` = seconds since the last move: a pointer that stopped before release gives no throw.
    endDrag(idle = 0) {
      cam.dragging = false;
      if (idle > 0.12 || Math.hypot(vlon, vlat) < 5) vlon = vlat = 0;
    },
    // Tilt (roll) by `deg`, e.g. shift + horizontal drag; the camera reset clears it.
    rollBy(deg) { cam.roll = wrapLon(cam.roll + deg); },
    // Zoom: factor < 1 moves closer (altitude scaled), > 1 away.
    zoom(factor) { cam.dist = clamp(1 + (cam.dist - 1) * factor, DIST_MIN, DIST_MAX); },
    // Advance inertia / auto-rotate by dt seconds. Returns true if the view changed.
    update(dt) {
      if (cam.dragging) return false;
      let moved = false;
      if (vlon !== 0 || vlat !== 0) {
        cam.lon = wrapLon(cam.lon + vlon * dt);
        cam.lat = clamp(cam.lat + vlat * dt, -90, 90);
        if (cam.lat === 90 || cam.lat === -90) vlat = 0;
        const k = Math.exp(-3 * dt);
        vlon *= k; vlat *= k;
        if (Math.hypot(vlon, vlat) < 0.5) vlon = vlat = 0;
        moved = true;
      }
      if (cam.autoRotate) { cam.lon = wrapLon(cam.lon - AUTO_ROTATE_DEG_PER_S * dt); moved = true; }
      return moved;
    },
  };
  return api;
}
