// Node test for the colour palettes (T16, src/palettes.js; docs/SPEC-T16-palettes.md).
//   1. tables: 17 stops in [0,1], resampled endpoints = anchor endpoints, generated WGSL numbers == JS tables
//   2. default palette: the WGSL legacy function is byte-identical to the pre-T16 one (fixture), the CPU mirror equals the
//      legacy formula at 1001 points for every mode, and no render shader defines its own colormap any more
//   3. lightness (OKLab L): sequential tables strictly increase (dark = low); the diverging blue-orange table rises to the
//      centre and falls; the other palettes' diverging variant is their sequential table
//   4. colour-blind safety (Machado, Oliveira & Fernandes 2009, severity 1.0: protanopia, deuteranopia, tritanopia): the
//      smallest colour difference between adjacent table stops, and between mirror stops of the diverging table
//   5. overlays (terrain contour / rim ink, sun marker, grid ink) stay readable on every palette colour
import { readFileSync } from 'node:fs';
import {
  PALETTES, TABLES, LUT_N, paletteWGSL, LEGACY_COLORMAP_WGSL, paletteColor, legacyColormap, lutColor, toOKLab, deltaE, contrast,
  gridInk, terrainLineInk, terrainRimInk, resample, isSequentialMode,
} from '../src/palettes.js';

let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };
const mixc = (a, b, f) => a.map((v, i) => v + (b[i] - v) * f);
const fixed = PALETTES.filter(p => !p.legacy);

// ---- 1. tables
for (const p of fixed) for (const kind of ['div', 'seq']) {
  const t = TABLES[p.id][kind];
  const ok = t.length === LUT_N && t.every(c => c.length === 3 && c.every(v => v >= 0 && v <= 1));
  check(`${p.id}.${kind}: ${LUT_N} stops in [0,1]`, ok);
  const hex = (s) => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16) / 255);
  const a = p[kind];
  check(`${p.id}.${kind}: endpoints equal the anchor endpoints`,
    deltaE(t[0], hex(a[0])) < 0.05 && deltaE(t[LUT_N - 1], hex(a[a.length - 1])) < 0.05);
}
{
  // generated WGSL: every number of the LUT, in order, equals the JS tables
  const body = paletteWGSL.slice(paletteWGSL.indexOf('var<private> PAL_LUT'), paletteWGSL.indexOf('const INK_SWITCH'));
  const nums = [...body.matchAll(/vec3f\(([^)]*)\)/g)].map(m => m[1].split(',').map(Number));
  const expect = fixed.flatMap(p => [...TABLES[p.id].div, ...TABLES[p.id].seq]);
  check('WGSL LUT == JS tables', nums.length === expect.length && nums.every((c, i) => c.every((v, k) => Math.abs(v - expect[i][k]) < 1e-9)), `${nums.length} stops`);
}

// ---- 2. default palette
{
  const fixture = readFileSync(new URL('./fixtures/render-sphere-t8d.wgsl', import.meta.url), 'utf8');
  const legacy = fixture.slice(fixture.indexOf('fn colormap'), fixture.indexOf('}\n', fixture.indexOf('return mix(base, crest')) + 1);
  check('legacy colormap WGSL is byte-identical to the T8d original', legacy === LEGACY_COLORMAP_WGSL);
  check('generated WGSL contains the legacy function and palette 0 returns it', paletteWGSL.includes(LEGACY_COLORMAP_WGSL) && /params\.palette == 0u\) \{ return colormap\(t\); \}/.test(paletteWGSL));
  let worst = 0;
  for (const mode of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) for (let k = 0; k <= 1000; k++) {
    const t = -1.2 + 2.4 * k / 1000; // includes values beyond +-1 (clamped)
    const a = paletteColor('default', t, mode), b = legacyColormap(Math.min(1, Math.max(-1, t)));
    worst = Math.max(worst, ...a.map((v, i) => Math.abs(v - b[i])));
  }
  check('default == legacy colormap at 1001 points x 11 modes', worst === 0, `worst ${worst}`);
  for (const f of ['render.wgsl', 'sphere-display.wgsl']) {
    const s = readFileSync(new URL('../src/shaders/' + f, import.meta.url), 'utf8');
    check(`${f} has no own colormap (palette code is shared)`, !/fn colormap\(/.test(s) && /palette_color\(/.test(s));
  }
}

// ---- 3. lightness
const L = (c) => toOKLab(c)[0];
for (const p of fixed) {
  const seqL = TABLES[p.id].seq.map(L);
  check(`${p.id}.seq: lightness strictly increasing`, seqL.every((v, i) => i === 0 || v > seqL[i - 1]), `L ${seqL[0].toFixed(2)} -> ${seqL[LUT_N - 1].toFixed(2)}`);
}
for (const p of fixed.filter(p => p.div === p.seq)) {
  const dl = TABLES[p.id].div.map(L);
  check(`${p.id}.div: lightness strictly increasing (sequential palette used on signed fields)`, dl.every((v, i) => i === 0 || v > dl[i - 1]));
}
{
  const l = TABLES.cvd.div.map(L), mid = (LUT_N - 1) / 2;
  const up = l.slice(0, mid + 1).every((v, i, a) => i === 0 || v > a[i - 1]);
  const down = l.slice(mid).every((v, i, a) => i === 0 || v < a[i - 1]);
  check('cvd.div: lightness rises to the white centre and falls again (blue / orange arms)', up && down, `centre L ${l[mid].toFixed(2)}, ends ${l[0].toFixed(2)} / ${l[LUT_N - 1].toFixed(2)}`);
}

// ---- 4. colour-blind simulation (linear RGB matrices, Machado et al. 2009, severity 1.0)
const MACHADO = {
  protanopia:   [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
  deuteranopia: [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
  tritanopia:   [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
};
const toLin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const fromLin = (c) => (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.max(c, 0) ** (1 / 2.4) - 0.055);
export const simulate = (kind, c) => {
  const lin = c.map(toLin), m = MACHADO[kind];
  return m.map(row => Math.min(1, Math.max(0, fromLin(row[0] * lin[0] + row[1] * lin[1] + row[2] * lin[2]))));
};
const MIN_STEP = 2.0;     // OKLab dE x 100 between adjacent of the 17 stops (about one just-noticeable difference)
const MIN_MIRROR = 8.0;   // the diverging table's +-x stops (x >= 2 of 8, i.e. |value| >= 0.25) must differ by about 4 JND (sign readable)
const rows = [];
for (const p of fixed) for (const kind of ['div', 'seq']) {
  const t = TABLES[p.id][kind];
  const res = { name: `${p.id}.${kind}` };
  for (const v of ['normal', ...Object.keys(MACHADO)]) {
    const s = t.map(c => (v === 'normal' ? c : simulate(v, c)));
    res[v] = Math.min(...s.slice(1).map((c, i) => deltaE(c, s[i])));
    if (kind === 'div') res[v + 'Mirror'] = Math.min(...[1, 2, 3, 4, 5, 6, 7, 8].map(k => deltaE(s[8 - k], s[8 + k])).slice(1)); // skip +-1 stop (colours near the centre)
  }
  rows.push(res);
}
console.log('\nminimum adjacent-step dE (OKLab x 100) / minimum mirror dE of the diverging tables, per vision type:');
for (const r of rows) console.log(`  ${r.name.padEnd(12)} normal ${r.normal.toFixed(2)}  prot ${r.protanopia.toFixed(2)}  deut ${r.deuteranopia.toFixed(2)}  trit ${r.tritanopia.toFixed(2)}` +
  (r.normalMirror !== undefined ? `   mirror: ${r.normalMirror.toFixed(1)} / ${r.protanopiaMirror.toFixed(1)} / ${r.deuteranopiaMirror.toFixed(1)} / ${r.tritanopiaMirror.toFixed(1)}` : ''));
console.log('');
for (const r of rows.filter(r => r.name.startsWith('cvd.') || r.name.startsWith('viridis.') || r.name.startsWith('grey.'))) {
  for (const v of ['normal', ...Object.keys(MACHADO)]) check(`${r.name}: adjacent steps >= ${MIN_STEP} dE (${v})`, r[v] >= MIN_STEP, r[v].toFixed(2));
}
for (const v of ['normal', ...Object.keys(MACHADO)]) check(`cvd.div: +-x stops >= ${MIN_MIRROR} dE apart, x >= 2 stops (${v})`, rows.find(r => r.name === 'cvd.div')[v + 'Mirror'] >= MIN_MIRROR, rows.find(r => r.name === 'cvd.div')[v + 'Mirror'].toFixed(1));
for (const r of rows.filter(r => !/^(cvd|viridis|grey)\./.test(r.name))) {
  for (const v of ['normal', ...Object.keys(MACHADO)]) check(`${r.name}: adjacent steps >= ${MIN_STEP} dE (${v})`, r[v] >= MIN_STEP, r[v].toFixed(2));
}

// ---- 5. overlays: contrast of the inks against every field colour (128 samples per table, plus the default map)
const TINT = [0.86, 0.52, 0.20], LINE = [1.0, 0.8, 0.42], RIM = [1.0, 0.96, 0.88];
const SUN_DOT = [1.0, 0.92, 0.15], SUN_RIM = [0.10, 0.07, 0.0];
const MIN_LINE = 2.5, MIN_SUN = 3.0, MIN_GRID_DE = 2.0;
function overlays(field) {
  const withTint = mixc(field, TINT, 0.30); // strongest tint (terrain overlay strength)
  return { field, line: contrast(mixc(withTint, terrainLineInk(withTint), 0.85), withTint),
    rim: contrast(mixc(withTint, terrainRimInk(withTint), 0.90), withTint),
    sun: Math.max(contrast(SUN_DOT, field), contrast(mixc(field, SUN_RIM, 0.85), field)),
    gridDE: deltaE(field, mixc(field, gridInk(field), 0.12)) };
}
const sets = { default: Array.from({ length: 129 }, (_, k) => legacyColormap(-1 + 2 * k / 128)) };
for (const p of fixed) sets[p.id] = ['div', 'seq'].flatMap(k => Array.from({ length: 129 }, (_, i) => lutColor(TABLES[p.id][k], i / 128)));
console.log('overlay readability (worst case over the colour range): terrain line / rim contrast, sun marker contrast, grid dE');
for (const [id, cols] of Object.entries(sets)) {
  const o = cols.map(overlays);
  const w = (key) => Math.min(...o.map(x => x[key]));
  console.log(`  ${id.padEnd(8)} line ${w('line').toFixed(2)}  rim ${w('rim').toFixed(2)}  sun ${w('sun').toFixed(2)}  grid ${w('gridDE').toFixed(2)}`);
  if (id === 'default') continue; // the default overlays are unchanged from T13b / T17
  check(`${id}: terrain contour ink contrast >= ${MIN_LINE}`, w('line') >= MIN_LINE, w('line').toFixed(2));
  check(`${id}: terrain footprint rim contrast >= ${MIN_LINE}`, w('rim') >= MIN_LINE, w('rim').toFixed(2));
  check(`${id}: sun marker (dot or dark rim) contrast >= ${MIN_SUN}`, w('sun') >= MIN_SUN, w('sun').toFixed(2));
  check(`${id}: grid line visible (dE >= ${MIN_GRID_DE})`, w('gridDE') >= MIN_GRID_DE, w('gridDE').toFixed(2));
}

check('mode classification: 6-9 sequential, others signed', [0, 1, 2, 3, 4, 5, 10].every(m => !isSequentialMode(m)) && [6, 7, 8, 9].every(isSequentialMode));
console.log('\nRESULT: ' + (failed ? `FAIL (${failed})` : 'PASS'));
process.exit(failed ? 1 : 0);
