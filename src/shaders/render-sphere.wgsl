// Equirectangular renderer for the sphere geometry (T7c). Shared code (bindings, colormap, scales,
// display modes, field sampling, graticule helpers) is in sphere-display.wgsl, concatenated in front of
// this file by src/geometries/sphere.js; read its header for the buffer layouts and display modes.
//
// Map: the canvas is 2:1 (view.aspect), x = longitude 0..360 deg left to right, y = latitude
// with NORTH AT THE TOP (uv.y = 0 is the north pole), so the row index is flipped relative to
// the buffer (row 0 = south). Nearest-cell lookup by default, bilinear when View.misc.x = 1.
// Optional terrain overlay (sphere-display.wgsl) under the graticule.
// A faint graticule (every 30 deg) is drawn for orientation, and the sun marker (View.sun, T13b) on top.

@fragment
fn fs(in: VertOut) -> @location(0) vec4f {
  // Graticule distances (derivatives taken in uniform control flow, before any branching).
  let lon_deg = in.uv.x * 360.0;
  let lat_deg = 90.0 - in.uv.y * 180.0;
  let px_lon  = fwidth(lon_deg);
  let px_lat  = fwidth(lat_deg);
  let dlon    = abs(lon_deg - 30.0 * round(lon_deg / 30.0));
  let dlat    = abs(lat_deg - 30.0 * round(lat_deg / 30.0));
  let on_grid = grid_line(dlon, px_lon) || grid_line(dlat, px_lat);

  let phi = (0.5 - in.uv.y) * PI;
  // Sun marker distance (chord to View.sun) and its gradient, in uniform control flow; the overlay is a no-op while sun.w = 0.
  let lam = in.uv.x * 2.0 * PI;
  let sun_d = sun_chord(vec3f(cos(phi) * cos(lam), cos(phi) * sin(lam), sin(phi)));
  let sun_fw = fwidth(sun_d);
  var col = display_color(sample_raw(in.uv.x, phi));
  // Terrain overlay (View.misc.w > 0, uniform flag so the derivative stays in uniform control flow).
  if (view.misc.w > 0.0) {
    let hs = sample_src(in.uv.x, phi, 1u);
    col = terrain_overlay(col, hs, fwidth(hs));
  }
  if (on_grid) { col = mix(col, palette_grid_ink(col), 0.12); }
  col = sun_overlay(col, sun_d, sun_fw);
  return vec4f(col, 1.0);
}
