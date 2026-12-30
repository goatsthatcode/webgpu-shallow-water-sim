// Browser test for T11a presets. Embeds the real page (index.html?test) in an iframe; main.js hands its GPU
// device to window.__appDevice before creating any buffer (buffer tracking + validation errors) and exposes
// window.__app = { sim, device }. For every sphere preset, then every flat preset, then back to the sphere:
//  a. applying it through the preset <select> sets the expected controls (test case, display, gain = the
//     preset's explicit gain or defaultGainFor(display), moisture, depth / omega / sigma / speed, view, camera)
//     and shows its description;
//  b. 300 steps (sphere) / 200 steps (flat) later the state is finite (sphere: depth positive, h plausible);
//  c. no leaks: the live buffer count when a preset is re-applied (second pass over all presets, after the
//     other geometry) equals the count at its first application (counts differ between presets because
//     RK4 / LF / spectral schemes own different buffers); no WebGPU validation errors.
const out = document.getElementById('out');
const log = (s) => { out.textContent += s + '\n'; };
let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

const live = new Set(), latest = {}, errors = [];
window.__appDevice = (device) => {
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  const orig = device.createBuffer.bind(device);
  device.createBuffer = (d) => {
    const b = orig(d.label === 'rb' ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
    const bd = b.destroy.bind(b);
    b.destroy = () => { live.delete(b); bd(); };
    live.add(b); if (d.label) latest[d.label] = b;
    return b;
  };
};
async function readback(device, buf, bytes) {
  const stage = device.createBuffer({ label: 'rb', size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, stage, 0, bytes);
  device.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const o = new Float32Array(stage.getMappedRange().slice(0));
  stage.unmap(); stage.destroy();
  return o;
}

async function main() {
  const frame = document.createElement('iframe');
  frame.src = '../index.html?test';
  document.body.appendChild(frame);
  let app;
  for (let k = 0; k < 200 && !(app = frame.contentWindow?.__app); k++) await sleep(100);
  if (!app) { log('app did not start'); log('RESULT: FAIL'); return; }
  const { sim, device } = app, doc = frame.contentDocument, W = frame.contentWindow;
  const $ = (id) => doc.getElementById(id);
  const fire = (el, type) => el.dispatchEvent(new W.Event(type, { bubbles: true }));
  await sleep(500);
  if ($('pause-btn').textContent !== 'play') $('pause-btn').click(); // stop the page loop: the test steps the sim itself
  await sleep(200);
  const near = (a, b, tol = 1e-6) => Math.abs(a - b) <= tol;
  const visible = (id) => { const el = $(id); const g = el.closest('label') ?? el; return W.getComputedStyle(g).display !== 'none'; };

  check('page starts on the sphere with test case bump, moisture on', sim.geometry.id === 'sphere' && sim.testCase === 'bump' && $('moisture-check').checked);
  check('preset menu visible on the sphere', $('preset-label').style.display !== 'none' && $('preset-select').options.length >= 8,
    `(${[...$('preset-select').options].map(o => o.value).join(', ')})`);

  async function runSteps(n) {
    for (let s = 0; s < n; s += 30) { const e = device.createCommandEncoder(); sim.tick(e, Math.min(30, n - s)); device.queue.submit([e.finish()]); }
    const e = device.createCommandEncoder(); sim.render(e, W.document.getElementById('canvas').getContext('webgpu').getCurrentTexture().createView()); device.queue.submit([e.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  const seenLive = {};
  async function applyAndCheck(p) {
    const g = sim.geometry;
    $('preset-select').value = p.id; fire($('preset-select'), 'change');
    await sleep(50);
    const errs = [];
    const exp = (name, ok) => { if (!ok) errs.push(name); };
    if (p.testCase) exp(`testCase ${sim.testCase}`, sim.testCase === p.testCase && $('case-select').value === p.testCase);
    if (p.display !== undefined) exp(`display ${sim.mode}`, sim.mode === p.display && $('display-select').value === String(p.display));
    const wantGain = p.gain ?? g.defaultGainFor?.(sim.mode) ?? g.defaultGain;
    exp(`gain ${sim.gain} want ${wantGain}`, near(sim.gain, wantGain) && near(+$('gain-slider').value, wantGain));
    exp(`moisture ${sim.moisture}`, sim.moisture === (p.moisture ?? true) && $('moisture-check').checked === sim.moisture);
    const vals = { ...(p.values ?? {}) };
    if (p.omega !== undefined) vals['omega-slider'] = p.omega;
    if (p.depth !== undefined) vals['H-slider'] = p.depth;
    if (p.sigma !== undefined) vals['sigma-slider'] = p.sigma;
    for (const [id, v] of Object.entries(vals)) exp(`${id}=${$(id).value} want ${v}`, near(+$(id).value, v));
    if (p.depth !== undefined) exp(`geometry depth ${g.sliders['H-slider'].value}`, near(g.sliders['H-slider'].value, p.depth) && visible('H-slider'));
    if (p.omega !== undefined) exp(`omega ${g.sliders['omega-slider'].value}`, near(g.sliders['omega-slider'].value, p.omega));
    if (p.sigma !== undefined) exp(`sigma ${sim.sigma}`, near(sim.sigma, p.sigma));
    if (p.view) exp(`view ${sim.view}`, sim.view === p.view && $('view-select').value === p.view);
    if (p.camera) exp(`camera ${sim.camera.lon},${sim.camera.lat},${sim.camera.dist}`, near(sim.camera.lon, ((p.camera.lon + 180) % 360 + 360) % 360 - 180) && near(sim.camera.lat, p.camera.lat) && near(sim.camera.dist, p.camera.distance ?? sim.camera.dist) && !sim.camera.autoRotate);
    if (p.layers !== undefined) exp(`layers ${sim.layerMode}`, sim.layerMode === (p.layers === 2 ? 1 : 0));
    if (p.scheme) exp(`scheme ${sim.scheme}`, sim.scheme === p.scheme);
    {
      // terrain overlay: checkbox shown iff the case has topography; on when the preset says so (else by case default)
      const info = g.terrainInfo ?? null, wantOn = !!info && (p.terrain ?? true);
      exp(`terrain checkbox visible ${visible('terrain-check')} want ${!!info && !!g.views}`, visible('terrain-check') === (!!info && !!g.views));
      exp(`terrain ${sim.terrain} want ${wantOn}`, sim.terrain === wantOn && $('terrain-check').checked === wantOn);
      if (p.terrain) exp('preset with terrain:true has a case with topography', !!info);
    }
    exp('step reset to 0', sim.step === 0);
    exp('description shown', p.description ? $('preset-desc').textContent === p.description && $('preset-desc').style.display !== 'none' : $('preset-desc').style.display === 'none');
    const steps = g.id === 'sphere' ? 300 : 200;
    await runSteps(steps);
    const n = sim.nx * sim.ny;
    const st = await readback(device, latest[`state-${sim.readBuf}`], n * 6 * 4);
    let finite = true; for (const v of st) if (!Number.isFinite(v)) { finite = false; break; }
    let hmin = Infinity, hmax = -Infinity;
    for (let k = 0; k < n; k++) { hmin = Math.min(hmin, st[k]); hmax = Math.max(hmax, st[k]); }
    exp('finite', finite);
    if (g.id === 'sphere') exp(`h range ${hmin.toFixed(0)}..${hmax.toFixed(0)}`, hmin > 100 && hmax < 20000);
    const key = `${g.id}:${p.id}`;
    if (seenLive[key] === undefined) seenLive[key] = live.size;
    else exp(`live buffers ${live.size} vs ${seenLive[key]} at first application`, live.size === seenLive[key]);
    check(`${g.id} preset ${p.id.padEnd(18)}`, errs.length === 0 && errors.length === 0,
      `${errs.length ? 'mismatch: ' + errs.join('; ') : ''} | t=${g.formatTime ? g.formatTime(sim.simTime) : sim.simTime.toFixed(1)} h ${hmin.toPrecision(5)}..${hmax.toPrecision(5)} gain ${sim.gain} | ${errors.slice(0, 2).join(' / ')}`);
  }

  for (const p of sim.geometry.presets) await applyAndCheck(p);
  // the default preset restores the page start state (incl. the kelvin depth changed by hand)
  $('case-select').value = 'bump'; fire($('case-select'), 'change');
  const bumpDepth = sim.geometry.sliders['H-slider'].value; // left by the adjustment presets
  $('case-select').value = 'kelvin'; fire($('case-select'), 'change');
  $('H-slider').value = 3000; fire($('H-slider'), 'input');
  check('kelvin depth slider visible, sigma hidden, per-case depth kept', visible('H-slider') && !visible('sigma-slider') && sim.geometry.sliders['H-slider'].value === 3000);
  $('case-select').value = 'bump'; fire($('case-select'), 'change');
  check(`bump keeps its own depth (${bumpDepth}) after kelvin was changed`, sim.geometry.sliders['H-slider'].value === bumpDepth && +$('H-slider').value === bumpDepth);
  $('preset-select').value = 'default'; fire($('preset-select'), 'change'); await sleep(50);
  sim.geometry.setTestCase('kelvin');
  check('default preset restores per-case depths (kelvin back to 500)', sim.geometry.sliders['H-slider'].value === 500);
  sim.geometry.setTestCase('bump');
  check('default preset: bump, Omega 1, sigma 0.1, depth 5960, moisture on, speed 2, gain 25', sim.testCase === 'bump' && near(sim.geometry.sliders['omega-slider'].value, 1)
    && near(sim.sigma, 0.1) && sim.geometry.sliders['H-slider'].value === 5960 && sim.moisture && $('speed-slider').value === '2' && sim.gain === 25);

  // "(custom)" state: a user edit of any preset-settable control flips the menu; re-applying restores it
  async function customCheck(geo, presetId, edits) {
    const sel = $('preset-select'), desc = $('preset-desc');
    const custom = () => sel.value === 'custom' && sel.selectedOptions[0].disabled && /^\(custom\)/.test(sel.selectedOptions[0].textContent)
      && !desc.textContent.startsWith(sim.geometry.presets.find(x => x.id === presetId).description.slice(0, 20));
    sel.value = presetId; fire(sel, 'change'); await sleep(50);
    const p = sim.geometry.presets.find(x => x.id === presetId);
    check(`${geo} custom: applying '${presetId}' shows it (no custom option, description shown)`, sel.value === presetId && ![...sel.options].some(o => o.value === 'custom') && desc.textContent === p.description);
    for (const [name, change] of edits) {
      sel.value = presetId; fire(sel, 'change'); await sleep(30);
      change();
      check(`${geo} custom: ${name} -> select shows (custom), neutral note`, custom() && desc.style.display !== 'none' && desc.textContent !== p.description, `(select=${sel.value}, note="${desc.textContent.slice(0, 30)}")`);
      sel.value = presetId; fire(sel, 'change'); await sleep(30);
      check(`${geo} custom: re-applying '${presetId}' after ${name} restores it`, sel.value === presetId && ![...sel.options].some(o => o.value === 'custom') && desc.textContent === p.description && sim.step === 0);
    }
  }
  await customCheck('sphere', 'kelvin-wave', [
    ['gain slider', () => { $('gain-slider').value = 60; fire($('gain-slider'), 'input'); }],
    ['speed slider', () => { $('speed-slider').value = 7; fire($('speed-slider'), 'input'); }],
    ['display select', () => { $('display-select').value = '1'; fire($('display-select'), 'change'); }],
    ['view select', () => { $('view-select').value = 'globe'; fire($('view-select'), 'change'); }],
    ['moisture checkbox', () => { $('moisture-check').checked = true; fire($('moisture-check'), 'change'); }],
    ['test case select', () => { $('case-select').value = 'ws5'; fire($('case-select'), 'change'); }],
  ]);
  {
    const sel = $('preset-select'); // repeated edits keep a single custom entry; geometry switch resets to default
    $('gain-slider').value = 30; fire($('gain-slider'), 'input'); $('gain-slider').value = 31; fire($('gain-slider'), 'input');
    check('custom: one (custom) entry after repeated edits', [...sel.options].filter(o => o.value === 'custom').length === 1 && sel.value === 'custom');
  }

  // terrain checkbox (T17): hidden for cases without topography, shown + on for ws5 (manual selection too),
  // toggling it redraws while paused and marks the preset menu (custom) like any control; the preset's own
  // application does not.
  {
    const sel = $('preset-select');
    $('case-select').value = 'rh4'; fire($('case-select'), 'change');
    check('terrain: hidden and off for rh4', !visible('terrain-check') && !sim.terrain && sim.terrainInfo === null);
    $('case-select').value = 'ws5'; fire($('case-select'), 'change');
    check('terrain: manual ws5 selection shows the checkbox, on by default, with caption',
      visible('terrain-check') && sim.terrain && $('terrain-check').checked && $('terrain-note').style.display !== 'none' && /500 m.*2000 m/.test($('terrain-note').textContent), `"${$('terrain-note').textContent}"`);
    $('preset-select').value = 'mountain'; fire($('preset-select'), 'change'); await sleep(50);
    check('terrain: mountain preset turns it on, menu not (custom)', sim.terrain && sel.value === 'mountain' && ![...sel.options].some(o => o.value === 'custom'));
    $('terrain-check').checked = false; fire($('terrain-check'), 'change'); await sleep(30);
    check('terrain: unchecking turns it off, caption hidden, menu shows (custom)', !sim.terrain && sel.value === 'custom' && $('terrain-note').style.display === 'none');
    $('preset-select').value = 'mountain'; fire($('preset-select'), 'change'); await sleep(50);
    check('terrain: re-applying the mountain preset turns it on again', sim.terrain && $('terrain-check').checked && sel.value === 'mountain');
    $('preset-select').value = 'rossby-wave'; fire($('preset-select'), 'change'); await sleep(50);
    check('terrain: next preset (no topography) hides it', !visible('terrain-check') && !sim.terrain);
  }

  // flat: switch geometry, apply every flat preset (explicit gain honoured), back to the sphere
  $('geometry-select').value = 'flat'; fire($('geometry-select'), 'change'); await sleep(100);
  check('flat: preset menu populated, description line handled', $('preset-select').options.length >= 1,
    `(${[...$('preset-select').options].map(o => o.value).join(', ')})`);
  check('flat: gain slider range back to the page 1..40', $('gain-slider').max === '40');
  check('flat: geometry switch resets the menu to default (no custom)', $('preset-select').value === 'default' && ![...$('preset-select').options].some(o => o.value === 'custom'));
  await customCheck('flat', 'gravity-waves', [
    ['tau slider', () => { $('tau-slider').value = 600; fire($('tau-slider'), 'input'); }],
    ['scheme select', () => { $('scheme-select').value = 'rk4'; fire($('scheme-select'), 'change'); }],
    ['layer button', () => { $('layer2-btn').click(); }],
  ]);
  for (const p of sim.geometry.presets) await applyAndCheck(p);
  $('geometry-select').value = 'sphere'; fire($('geometry-select'), 'change'); await sleep(100);
  check('back on sphere: gain range 1..200, presets listed', $('gain-slider').max === '200' && $('preset-select').options.length >= 8);
  log('-- second pass (leak check vs first application) --');
  for (const p of sim.geometry.presets) await applyAndCheck(p);
  $('geometry-select').value = 'flat'; fire($('geometry-select'), 'change'); await sleep(100);
  for (const p of sim.geometry.presets) await applyAndCheck(p);
  $('geometry-select').value = 'sphere'; fire($('geometry-select'), 'change'); await sleep(100);
  log(`live buffers at the end: ${live.size} (sphere, preset menu at default)`);
  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log(`\nRESULT: ${failed ? 'FAIL (' + failed + ')' : 'PASS'}`);
}
main().catch(e => { log('ERROR ' + e.stack); log('RESULT: FAIL'); });
