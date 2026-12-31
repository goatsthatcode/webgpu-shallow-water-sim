// Colour palettes (T16), shared by the flat renderer (render.wgsl) and the sphere map + globe
// (sphere-display.wgsl). ONE source: this module generates the WGSL (`paletteWGSL`, prepended to every
// render shader by src/render.js) and the CPU mirror used by the tests. See docs/SPEC-T16-palettes.md.
//
// Design
//  - Params.palette (u32, slot 19 of the shared Params uniform) selects the palette; 0 = 'default'.
//  - 'default' keeps the original three-colour map (trough -> base -> crest) as the literal legacy WGSL
//    function, so its output is bit-identical to before T16.
//  - Every other palette has two tables of LUT_N = 17 RGB stops, linearly interpolated in the shader:
//      div  (signed quantities: SWE anomalies, vorticity, raw h, wind u): stop 0 = value -1, stop 8 = 0, stop 16 = +1
//      seq  (non-negative quantities: precip rate, accumulated precip, wind speed |u|; and the moisture
//            mode 6 whose value 0..1 is its colour position): stop 0 = 0 (dry / zero), stop 16 = 1.
//    The tables are resampled in OKLab from a few anchor colours, so the single palette select works for
//    every display mode (a sequential palette used on a signed quantity runs low -> high over -1 .. +1;
//    zero is the mid colour).
//  - Which modes are sequential is the shader's `palette_color(t, mode)`: modes 6 (q), 7 (precip rate), 8
//    (accumulated precip) and 9 (|u|) are sequential, everything else signed. t is the legacy colormap
//    argument in [-1, 1] (mode 6: t = 2 q/q_sat g - 1, so its sequential position is (t + 1) / 2).

export const LUT_N = 17;

const hex = (s) => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16) / 255);

// ---- colour maths (sRGB <-> linear <-> OKLab) -------------------------------------------------------
const toLin = (c) => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
const fromLin = (c) => c <= 0.0031308 ? c * 12.92 : 1.055 * Math.max(c, 0) ** (1 / 2.4) - 0.055;
export function toOKLab([r, g, b]) {
  const [R, G, B] = [r, g, b].map(toLin);
  const l = Math.cbrt(0.4122214708 * R + 0.5363325363 * G + 0.0514459929 * B);
  const m = Math.cbrt(0.2119034982 * R + 0.6806995451 * G + 0.1073969566 * B);
  const s = Math.cbrt(0.0883024619 * R + 0.2817188376 * G + 0.6299787005 * B);
  return [0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
          1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
          0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s];
}
export function fromOKLab([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3;
  const lin = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
               -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
               -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s];
  return lin.map(c => Math.min(1, Math.max(0, fromLin(c))));
}
// Colour difference in OKLab x 100 (about 2 = one just-noticeable difference).
export const deltaE = (a, b) => 100 * Math.hypot(...toOKLab(a).map((v, i) => v - toOKLab(b)[i]));
// Relative luminance (WCAG) of an sRGB colour and the contrast ratio of two colours.
export const relLum = ([r, g, b]) => 0.2126 * toLin(r) + 0.7152 * toLin(g) + 0.0722 * toLin(b);
export const contrast = (a, b) => { const x = relLum(a), y = relLum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };

// Resample anchor colours (evenly spaced) to n stops, interpolating in OKLab; values rounded to 4 decimals
// (the exact numbers written into the WGSL, so the CPU mirror and the shader agree).
export function resample(anchors, n = LUT_N) {
  const lab = anchors.map(c => toOKLab(typeof c === 'string' ? hex(c) : c));
  return Array.from({ length: n }, (_, k) => {
    const x = k / (n - 1) * (lab.length - 1), i = Math.min(Math.floor(x), lab.length - 2), f = x - i;
    return fromOKLab(lab[i].map((v, c) => v + (lab[i + 1][c] - v) * f)).map(v => Math.round(v * 1e4) / 1e4);
  });
}

// ---- anchors ----------------------------------------------------------------------------------------
// Sources: ColorBrewer 2.0 (Brewer, Harrower; Apache 2.0) RdBu / PuOr / Blues; viridis, inferno (van der Walt &
// Smith, matplotlib; CC0) and cividis (Nunez, Anderton & Renslow 2018; CC0) sampled at 9-10 points (the
// matplotlib / R viridisLite values) and resampled to 17 stops in OKLab. 'grey' is a straight OKLab lightness ramp.
const VIRIDIS = ['#440154', '#472d7b', '#3b528b', '#2c728e', '#21908c', '#27ad81', '#5dc863', '#aadc32', '#fde725'];
const INFERNO = ['#000004', '#1b0c41', '#4a0c6b', '#781c6d', '#a52c60', '#cf4446', '#ed6925', '#fb9b06', '#f7d13d', '#fcffa4'];
const CIVIDIS = ['#00204d', '#00336f', '#39486b', '#575c6d', '#707173', '#8a8779', '#a69d75', '#c4b56c', '#e4cf5b', '#ffea46'];
// Blues (ColorBrewer, 9 classes) reversed: dry = deep navy, heavy rain = pale, as in the default map (bright = wet).
const RAIN = ['#08306b', '#08519c', '#2171b5', '#4292c6', '#6baed6', '#9ecae1', '#c6dbef', '#deebf7', '#f7fbff'];
// Diverging blue - white - orange: blue half of ColorBrewer RdBu, orange half of ColorBrewer PuOr, shared centre #f7f7f7.
// Blue-orange lies on the blue-yellow axis that red-green colour-blind viewers (protan, deutan; ~8% of men) keep.
const BLUE_ORANGE = ['#053061', '#2166ac', '#4393c3', '#92c5de', '#d1e5f0', '#f7f7f7',
                     '#fee0b6', '#fdb863', '#e08214', '#b35806', '#7f3b08'];
const GREY = ['#0a0a0a', '#f6f6f6'];

// id 'default' is index 0 and has no table (legacy WGSL function).
export const PALETTES = [
  { id: 'default', label: 'default (blue)', legacy: true,
    description: 'The original blue map: indigo for negative, ocean blue at zero, pale seafoam for positive; one map for every mode.' },
  { id: 'cvd', label: 'colour-blind safe (blue-orange)', div: BLUE_ORANGE, seq: CIVIDIS,
    description: 'Signed fields: dark blue - white - dark orange (ColorBrewer RdBu / PuOr halves). Non-negative fields (moisture, rain, wind speed): cividis (dark blue to yellow). Both stay distinguishable under protan, deutan and tritan vision.' },
  { id: 'viridis', label: 'viridis (sequential)', div: VIRIDIS, seq: VIRIDIS,
    description: 'Perceptually uniform purple - teal - yellow. On signed fields zero is the teal mid colour.' },
  { id: 'rain', label: 'rain (blues)', div: RAIN, seq: RAIN,
    description: 'Navy to pale blue (ColorBrewer Blues reversed), made for precipitation. On signed fields zero is the mid blue.' },
  { id: 'inferno', label: 'inferno (sequential)', div: INFERNO, seq: INFERNO,
    description: 'Perceptually uniform black - purple - orange - pale yellow. On signed fields zero is the red-purple mid colour.' },
  { id: 'grey', label: 'greyscale (print)', div: GREY, seq: GREY,
    description: 'Uniform lightness ramp, black to white; survives black-and-white printing. On signed fields zero is mid grey.' },
];
export const PALETTE_IDS = PALETTES.map(p => p.id);
export const paletteIndex = (idOrIndex) => {
  const i = typeof idOrIndex === 'number' ? idOrIndex : PALETTE_IDS.indexOf(idOrIndex);
  if (!(i >= 0 && i < PALETTES.length)) throw new Error(`unknown palette '${idOrIndex}'`);
  return i;
};

// Resampled tables: TABLES[id] = { div: [[r,g,b] x 17], seq: [...] } (not for 'default').
export const TABLES = {};
for (const p of PALETTES) if (!p.legacy) TABLES[p.id] = { div: resample(p.div), seq: resample(p.seq) };

// ---- overlays (terrain contours, grid lines) in non-default palettes ---------------------------------
// The default palette keeps its original overlay colours (bit-identical output). In the others the field colour
// can be anywhere from black to white, so the overlay ink is chosen against the colour underneath: light on dark,
// dark on light (switch at relative luminance INK_SWITCH, where white and black ink have about the same contrast).
export const INK_SWITCH = 0.19;
export const INK_LIGHT = [1, 1, 1], INK_DARK = [0.04, 0.04, 0.06];
export const TERRAIN_LINE_LIGHT = [1.0, 0.8, 0.42], TERRAIN_LINE_DARK = [0.22, 0.10, 0.0];
export const TERRAIN_RIM_LIGHT = [1.0, 0.96, 0.88], TERRAIN_RIM_DARK = [0.05, 0.03, 0.0];
const lumApprox = ([r, g, b]) => 0.2126 * r ** 2.2 + 0.7152 * g ** 2.2 + 0.0722 * b ** 2.2; // the shader's cheap relative luminance
const isLight = (c) => lumApprox(c) > INK_SWITCH;
export const gridInk = (c) => (isLight(c) ? INK_DARK : INK_LIGHT);
export const terrainLineInk = (c) => (isLight(c) ? TERRAIN_LINE_DARK : TERRAIN_LINE_LIGHT);
export const terrainRimInk = (c) => (isLight(c) ? TERRAIN_RIM_DARK : TERRAIN_RIM_LIGHT);

// ---- WGSL --------------------------------------------------------------------------------------------
const f3 = (c) => `vec3f(${c.map(v => (Math.round(v * 1e4) / 1e4).toString()).map(s => (s.includes('.') || s.includes('e') ? s : s + '.0')).join(', ')})`;
const nonLegacy = PALETTES.filter(p => !p.legacy);

// Verbatim copy of the pre-T16 colormap (tests check that this text matches tests/fixtures/render-sphere-t8d.wgsl).
export const LEGACY_COLORMAP_WGSL = `fn colormap(t: f32) -> vec3f {
  let trough = vec3f(0.08, 0.02, 0.35);
  let base   = vec3f(0.03, 0.18, 0.42);
  let crest  = vec3f(0.72, 0.96, 0.98);
  if (t < 0.0) { return mix(base, trough, clamp(-t, 0.0, 1.0)); }
  return mix(base, crest, clamp(t, 0.0, 1.0));
}`;

export const paletteWGSL = `
// ---- palettes (generated by src/palettes.js; do not edit) ----
${LEGACY_COLORMAP_WGSL}

const PAL_N: u32 = ${LUT_N}u;
// Table k = 2 (palette - 1) + seq (0 = div, 1 = seq); LUT_N stops each.
var<private> PAL_LUT: array<vec3f, ${nonLegacy.length * 2 * LUT_N}> = array<vec3f, ${nonLegacy.length * 2 * LUT_N}>(
${nonLegacy.flatMap(p => [TABLES[p.id].div, TABLES[p.id].seq].map(t => t.map(f3).join(', '))).map(s => '  ' + s).join(',\n')}
);
const INK_SWITCH: f32 = ${INK_SWITCH};
const INK_LIGHT: vec3f = ${f3(INK_LIGHT)};
const INK_DARK: vec3f = ${f3(INK_DARK)};
const TERRAIN_LINE_LIGHT: vec3f = ${f3(TERRAIN_LINE_LIGHT)};
const TERRAIN_LINE_DARK: vec3f = ${f3(TERRAIN_LINE_DARK)};
const TERRAIN_RIM_LIGHT: vec3f = ${f3(TERRAIN_RIM_LIGHT)};
const TERRAIN_RIM_DARK: vec3f = ${f3(TERRAIN_RIM_DARK)};

fn pal_lut(k: u32, s: f32) -> vec3f {
  let x = clamp(s, 0.0, 1.0) * f32(PAL_N - 1u);
  let i = min(u32(x), PAL_N - 2u);
  let o = k * PAL_N + i;
  return mix(PAL_LUT[o], PAL_LUT[o + 1u], x - f32(i));
}

// Sequential (non-negative) display modes: 6 moisture q, 7 precipitation rate, 8 accumulated precipitation, 9 wind speed.
fn mode_is_sequential(mode: u32) -> bool { return mode >= 6u && mode <= 9u; }

// t: the legacy colour-map argument, clamped to [-1, 1]. Palette 0 is the original map for every mode.
fn palette_color(t: f32, mode: u32) -> vec3f {
  if (params.palette == 0u) { return colormap(t); }
  let seq = mode_is_sequential(mode);
  let s = select(0.5 * t + 0.5, select(t, 0.5 * t + 0.5, mode == 6u), seq);
  return pal_lut(2u * (params.palette - 1u) + select(0u, 1u, seq), s);
}

fn pal_is_light(c: vec3f) -> bool { return dot(pow(c, vec3f(2.2)), vec3f(0.2126, 0.7152, 0.0722)) > INK_SWITCH; }
// Overlay inks. Palette 0 keeps the original colours (white grid, amber terrain lines), the others pick light or dark ink
// against the field colour underneath.
fn palette_grid_ink(c: vec3f) -> vec3f {
  if (params.palette == 0u) { return vec3f(1.0); }
  return select(INK_LIGHT, INK_DARK, pal_is_light(c));
}
fn palette_terrain_line(c: vec3f, default_ink: vec3f) -> vec3f {
  if (params.palette == 0u) { return default_ink; }
  return select(TERRAIN_LINE_LIGHT, TERRAIN_LINE_DARK, pal_is_light(c));
}
fn palette_terrain_rim(c: vec3f, default_ink: vec3f) -> vec3f {
  if (params.palette == 0u) { return default_ink; }
  return select(TERRAIN_RIM_LIGHT, TERRAIN_RIM_DARK, pal_is_light(c));
}
`;

// Default-palette stub: the same entry points with the original behaviour hard-wired and no params.palette branch.
// The default pipeline is compiled from this, because a runtime `if (params.palette == 0u)` in the shader changes the
// compiler's code generation for the whole fragment function (the globe's limb pixels moved by up to 3/255 in tests):
// the stub keeps the default output byte-identical to the pre-T16 shaders (tests/palettes-gpu.js checks it).
export const paletteStubWGSL = `
// ---- palettes: default stub (generated by src/palettes.js; do not edit) ----
${LEGACY_COLORMAP_WGSL}
fn palette_color(t: f32, mode: u32) -> vec3f { return colormap(t); }
fn palette_grid_ink(c: vec3f) -> vec3f { return vec3f(1.0); }
fn palette_terrain_line(c: vec3f, default_ink: vec3f) -> vec3f { return default_ink; }
fn palette_terrain_rim(c: vec3f, default_ink: vec3f) -> vec3f { return default_ink; }
`;

// Shader text for render.js: palette code goes after the shader (it reads params.palette, declared there).
// usePalette false: the default-palette stub; true: the full tables (selected by Params.palette, 1..N).
export const withPalette = (src, usePalette) => src + (usePalette ? paletteWGSL : paletteStubWGSL);

// ---- CPU mirror ---------------------------------------------------------------------------------------
export const isSequentialMode = (mode) => mode >= 6 && mode <= 9;
const lerp3 = (a, b, f) => a.map((v, i) => v + (b[i] - v) * f);
export function lutColor(table, s) {
  const x = Math.min(1, Math.max(0, s)) * (LUT_N - 1), i = Math.min(Math.floor(x), LUT_N - 2);
  return lerp3(table[i], table[i + 1], x - i);
}
// Legacy map in f64 (the shader runs it in f32).
export function legacyColormap(t) {
  const trough = [0.08, 0.02, 0.35], base = [0.03, 0.18, 0.42], crest = [0.72, 0.96, 0.98];
  return t < 0 ? lerp3(base, trough, Math.min(1, -t)) : lerp3(base, crest, Math.min(1, t));
}
// palette: index or id; t: legacy argument (clamped here to [-1, 1]); mode: display mode number.
export function paletteColor(palette, t, mode) {
  const p = PALETTES[paletteIndex(palette)];
  t = Math.min(1, Math.max(-1, t));
  if (p.legacy) return legacyColormap(t);
  const seq = isSequentialMode(mode);
  return lutColor(seq ? TABLES[p.id].seq : TABLES[p.id].div, seq && mode !== 6 ? t : 0.5 * t + 0.5);
}
