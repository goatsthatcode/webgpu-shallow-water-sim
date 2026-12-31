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
    // MAP_READ buffers (readback stages, main.js's timestamp readout) may not get COPY_SRC
    const b = orig(d.label === 'rb' || (d.usage & GPUBufferUsage.MAP_READ) ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
    const bd = b.destroy.bind(b);
    b.destroy = () => { live.delete(b); bd(); };
    b.__l = d.label; live.add(b); if (d.label) latest[d.label] = b;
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
  const FCTRL = ['forcing-check', 'fmode-select', 'season-slider', 'sunlon-slider', 'deltah-slider', 'taurad-slider', 'taudrag-slider', 'couple-check', 'diurnal-check', 'daylen-slider'];
  check('forcing: checkbox default off and shown; sub-controls hidden while off', !$('forcing-check').checked && !sim.forcingEnabled && visible('forcing-check') && FCTRL.slice(1).every(id => !visible(id)));
  // T19: the menu is called 'scenario'; the test-case select lives in the closed <details> 'advanced: initial conditions', labelled 'initial condition'
  check("menu label text is 'scenario' (not 'preset'); tooltip says a scenario is a whole bundle and resets the run", /^scenario/.test($('preset-label').textContent.trim()) && !/preset/i.test($('preset-label').textContent) && /whole bundle/.test($('preset-label').title) && /resets the run/.test($('preset-label').title));
  check("initial-condition select: inside a closed <details id=ic-group> 'advanced: initial conditions', label 'initial condition', not 'test case'",
    $('case-select').closest('details') === $('ic-group') && !$('ic-group').open && $('ic-group').querySelector('summary').textContent === 'advanced: initial conditions' && /^initial condition/.test($('case-label').textContent.trim()) && !/test case/i.test($('case-label').textContent) && W.getComputedStyle($('ic-group')).display !== 'none');
  check('preset menu visible on the sphere', $('preset-label').style.display !== 'none' && $('preset-select').options.length >= 12,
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
    if (g.id === 'sphere') { // radiative forcing (T13c): the preset's settings on the sim and on the controls, visibility
      const fp = p.forcing, f = sim.forcing;
      exp(`forcing enabled ${f.enabled}`, f.enabled === !!fp?.enabled && $('forcing-check').checked === !!fp?.enabled);
      if (fp) {
        exp(`forcing values ${JSON.stringify(f)}`, f.mode === fp.mode && near(f.declination, fp.declination) && near(f.subsolarLon, fp.subsolarLon) && near(f.DeltaH, fp.DeltaH)
          && near(f.tauRad, fp.tauRad) && f.tauDrag === fp.tauDrag && f.couple === !!fp.couple && f.diurnal === !!fp.diurnal && (fp.dayLength === undefined || near(f.dayLength, fp.dayLength)));
        exp('forcing controls show the values', $('fmode-select').value === fp.mode && near(+$('season-slider').value, fp.declination) && near(+$('sunlon-slider').value, fp.subsolarLon)
          && near(+$('deltah-slider').value, fp.DeltaH) && near(+$('taurad-slider').value, fp.tauRad) && near(+$('taudrag-slider').value, fp.tauDrag) && $('couple-check').checked === !!fp.couple);
        exp('forcing sub-controls visible (sun longitude only for point-sun, coupling only with moisture)', ['fmode-select', 'season-slider', 'deltah-slider', 'taurad-slider', 'taudrag-slider'].every(visible)
          && visible('sunlon-slider') === (fp.mode === 'point-sun') && visible('couple-check') === sim.moisture);
        { // diurnal cycle (T13b): checkbox / day-length controls follow the preset; shown only in point-sun (slider only while on)
          const on = !!fp.diurnal && fp.mode === 'point-sun';
          exp('diurnal controls: checkbox shown iff point-sun, day length + sun readout shown iff the cycle is on',
            visible('diurnal-check') === (fp.mode === 'point-sun') && visible('daylen-slider') === on && $('diurnal-check').checked === !!fp.diurnal && sim.diurnalActive === on);
          if (on) exp(`day length slider ${$('daylen-slider').value} want ${fp.dayLength}; sun readout ${$('sunnow-val').textContent}`, near(+$('daylen-slider').value, fp.dayLength) && near(+$('sunnow-val').textContent, Math.round(fp.subsolarLon) % 360));
        }
        exp(`DeltaH ${f.DeltaH} <= 0.6 x depth ${sim.maxDeltaH}`, f.DeltaH <= sim.maxDeltaH + 1e-9);
        exp(`coupling ${sim.couplingActive}`, sim.couplingActive === (!!fp.couple && sim.moisture));
      } else {
        exp('forcing sub-controls hidden', FCTRL.slice(1).every(id => !visible(id)) && visible('forcing-check') && !sim.couplingActive);
      }
    } else exp('flat: all forcing controls hidden', FCTRL.every(id => !visible(id)));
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
    const key = `${g.id}${sim.resolution ?? ''}:${p.id}`; // per resolution (T18): the counts are compared within one
    // the moving-sun table ring (T13b) is created lazily on the scheme's first diurnal step and then lives as long as the
    // scheme (not a leak), so a preset applied before the first diurnal preset would otherwise see one buffer fewer in pass 1
    const nLive = [...live].filter((b) => b.__l !== 'sswe-forcing-rot').length;
    if (seenLive[key] === undefined) seenLive[key] = nLive;
    else exp(`live buffers ${nLive} vs ${seenLive[key]} at first application`, nLive === seenLive[key]);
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

  // forcing controls (T13c): visibility, ranges, DeltaH bound, drag-off end, custom state
  {
    const sel = $('preset-select');
    $('preset-select').value = 'default'; fire(sel, 'change'); await sleep(50);
    check('forcing: default preset leaves forcing off, controls hidden', !sim.forcingEnabled && FCTRL.slice(1).every(id => !visible(id)));
    $('forcing-check').checked = true; fire($('forcing-check'), 'change'); await sleep(30);
    check('forcing: ticking the checkbox enables it, shows season / DeltaH / tau controls (not sun lon), menu shows (custom)',
      sim.forcingEnabled && ['fmode-select', 'season-slider', 'deltah-slider', 'taurad-slider', 'taudrag-slider', 'couple-check'].every(visible) && !visible('sunlon-slider') && sel.value === 'custom');
    $('fmode-select').value = 'point-sun'; fire($('fmode-select'), 'change'); await sleep(30);
    check('forcing: point-sun shows the sun longitude slider', sim.forcing.mode === 'point-sun' && visible('sunlon-slider'));
    $('sunlon-slider').value = 270; fire($('sunlon-slider'), 'input'); $('season-slider').value = -12.5; fire($('season-slider'), 'input');
    check('forcing: sliders reach the sim (sun lon 270, season -12.5) and their value labels', sim.forcing.subsolarLon === 270 && sim.forcing.declination === -12.5 && $('sunlon-val').textContent === '270' && $('season-val').textContent === '-12.5');
    $('moisture-check').checked = false; fire($('moisture-check'), 'change');
    check('forcing: coupling checkbox hidden while moisture is off, back with moisture', !visible('couple-check') && ($('moisture-check').checked = true, fire($('moisture-check'), 'change'), visible('couple-check')));
    $('taudrag-slider').value = $('taudrag-slider').max; fire($('taudrag-slider'), 'input');
    check('forcing: tau_drag slider at its right end = off (Infinity), label "off"', sim.forcing.tauDrag === Infinity && $('taudrag-val').textContent === 'off');
    $('taudrag-slider').value = 20; fire($('taudrag-slider'), 'input');
    check('forcing: tau_drag 20 back', sim.forcing.tauDrag === 20 && $('taudrag-val').textContent === '20');
    $('taurad-slider').value = 3.5; fire($('taurad-slider'), 'input');
    check('forcing: tau_rad 3.5 days', sim.forcing.tauRad === 3.5 && $('taurad-val').textContent === '3.5');
    // DeltaH bound follows the depth (test case rest: depth slider)
    $('case-select').value = 'rest'; fire($('case-select'), 'change'); await sleep(30);
    check('rest case: depth slider (mean depth) visible, sigma hidden, depth 5000, DeltaH slider max 3000', visible('H-slider') && !visible('sigma-slider') && +$('H-slider').value === 5000 && +$('deltah-slider').max === 3000, `max ${$('deltah-slider').max}`);
    $('deltah-slider').value = 3000; fire($('deltah-slider'), 'input');
    $('H-slider').value = 2000; fire($('H-slider'), 'input'); await sleep(30);
    check('depth 2000: DeltaH 3000 clamped to 1200, slider max 1200, value label updated', sim.forcing.DeltaH === 1200 && +$('deltah-slider').max === 1200 && +$('deltah-slider').value === 1200 && $('deltah-val').textContent === '1200', `DeltaH ${sim.forcing.DeltaH} max ${$('deltah-slider').max}`);
    $('H-slider').value = 8000; fire($('H-slider'), 'input'); await sleep(30);
    check('depth 8000: slider max grows to 4800, DeltaH stays 1200', +$('deltah-slider').max === 4800 && sim.forcing.DeltaH === 1200);
    $('H-slider').value = 1000; fire($('H-slider'), 'input'); await sleep(30);
    check('depth 1000: DeltaH clamped to 600, step 50', sim.forcing.DeltaH === 600 && +$('deltah-slider').max === 600 && $('deltah-slider').step === '50');
    await runSteps(60);
    // a forcing preset, then edit -> custom, re-apply restores; a non-forcing preset switches forcing off but keeps the values
    sel.value = 'equinox-jets'; fire(sel, 'change'); await sleep(50);
    check('equinox-jets: season 0, DeltaH 3000 at depth 5000, forcing on, no (custom)', sim.forcingEnabled && sim.forcing.declination === 0 && sim.forcing.DeltaH === 3000 && +$('H-slider').value === 5000 && sel.value === 'equinox-jets');
    $('season-slider').value = 10; fire($('season-slider'), 'input');
    check('equinox-jets: moving the season slider -> (custom)', sel.value === 'custom' && sim.forcing.declination === 10);
    sel.value = 'equinox-jets'; fire(sel, 'change'); await sleep(50);
    check('equinox-jets re-applied: season back to 0, no (custom), state restarted', sim.forcing.declination === 0 && +$('season-slider').value === 0 && sel.value === 'equinox-jets' && sim.step === 0);
    $('taurad-slider').value = 4; fire($('taurad-slider'), 'input');
    sel.value = 'solstice-winter-jet'; fire(sel, 'change'); await sleep(50);
    check('solstice-winter-jet: declination 23.5, tau_rad back to 10 (presets set all forcing values)', sim.forcing.declination === 23.5 && sim.forcing.tauRad === 10 && +$('season-slider').value === 23.5, `slider ${$('season-slider').value}`);
    // diurnal cycle UI (T13b)
    sel.value = 'tidally-locked'; fire(sel, 'change'); await sleep(50);
    check('diurnal: tidally-locked preset is static; checkbox shown (point-sun), day-length slider hidden, sun lon slider shown', !sim.forcing.diurnal && visible('diurnal-check') && !visible('daylen-slider') && visible('sunlon-slider'));
    $('diurnal-check').checked = true; fire($('diurnal-check'), 'change'); await sleep(30);
    check('diurnal: ticking the checkbox shows day length + sun readout, menu shows (custom), sim active',
      sim.diurnalActive && visible('daylen-slider') && +$('daylen-slider').value === sim.forcing.dayLength && $('daylen-val').textContent === String(sim.forcing.dayLength) && sel.value === 'custom');
    $('daylen-slider').value = 36; fire($('daylen-slider'), 'input');
    check('diurnal: day length slider reaches the sim and its label (36 h)', sim.forcing.dayLength === 36 && $('daylen-val').textContent === '36');
    await runSteps(72); // 72 x 600 s = 12 h of a 36 h day = 120 deg westward from 180 E
    check('diurnal: the sun readout moves with the model clock (180 E -> 60 E after 12 h of a 36 h day)', near(sim.subsolarLonNow, 60, 1e-6), `${sim.subsolarLonNow}`);
    await sleep(1); sim.redraw(device.createCommandEncoder(), W.document.getElementById('canvas').getContext('webgpu').getCurrentTexture().createView());
    $('fmode-select').value = 'zonal-mean'; fire($('fmode-select'), 'change'); await sleep(30);
    check('diurnal: zonal-mean mode hides the diurnal controls (the day average has no cycle)', !visible('diurnal-check') && !visible('daylen-slider') && !sim.diurnalActive);
    $('fmode-select').value = 'point-sun'; fire($('fmode-select'), 'change'); await sleep(30);
    check('diurnal: back to point-sun: the setting is remembered and active again', visible('diurnal-check') && visible('daylen-slider') && sim.diurnalActive);
    for (const id of ['diurnal-cycle', 'slow-day']) {
      sel.value = id; fire(sel, 'change'); await sleep(50);
      check(`${id}: preset applied (diurnal on, point-sun, controls shown, step 0, readout ${$('sunnow-val').textContent})`, sim.diurnalActive && sim.step === 0 && sel.value === id && visible('daylen-slider'));
    }
    sel.value = 'solstice-winter-jet'; fire(sel, 'change'); await sleep(50);
    check('diurnal: a preset without the cycle (solstice-winter-jet, zonal-mean) leaves it off', !sim.forcing.diurnal && !visible('diurnal-check') && !visible('daylen-slider'));
    sel.value = 'rossby-wave'; fire(sel, 'change'); await sleep(50);
    check('a non-forcing preset switches forcing off and hides its controls (settings kept)', !sim.forcingEnabled && !$('forcing-check').checked && FCTRL.slice(1).every(id => !visible(id)) && sim.forcing.declination === 23.5);
    sel.value = 'sun-moisture'; fire(sel, 'change'); await sleep(50);
    check('sun-moisture: moisture on, coupling checked and active, display = tracer q', sim.moisture && $('couple-check').checked && sim.couplingActive && sim.mode === 6);
    await runSteps(100);
    $('moisture-check').checked = false; fire($('moisture-check'), 'change');
    check('moisture off: coupling inactive, checkbox hidden; on again: coupling restored', !sim.couplingActive && !visible('couple-check') && ($('moisture-check').checked = true, fire($('moisture-check'), 'change'), sim.couplingActive && visible('couple-check')));
    // test-case change keeps forcing settings; display modes 9 / 10 exist
    check('display list has wind speed (9) and zonal wind (10)', [...$('display-select').options].some(o => o.value === '9') && [...$('display-select').options].some(o => o.value === '10'));
    for (const m of [9, 10]) { $('display-select').value = String(m); fire($('display-select'), 'change'); await runSteps(2); check(`display mode ${m}: sim mode ${sim.mode}, default gain 5`, sim.mode === m && sim.gain === 5); }
  }

  // precipitation presets (T15): display = precipitation rate, moisture on, rain actually falls (finite, non-negative, > 0)
  // after a few model days; at T42 (default) and T63 (steps scaled to the same model time)
  {
    const sel = $('preset-select'), rsel = $('resolution-select');
    const PRE = { 'mountain-rain': { days: 4, coupled: false }, 'rain-belt-solstice': { days: 6, coupled: true }, 'sun-chasing-rain': { days: 6, coupled: true }, 'jet-rain': { days: 4, coupled: false } };
    const ids = sim.geometry.presets.map((p) => p.id);
    check('T15 presets exist: ' + Object.keys(PRE).join(', '), Object.keys(PRE).every((id) => ids.includes(id)));
    for (const r of ['T42', 'T63']) {
      if (rsel.value !== r) { rsel.value = r; fire(rsel, 'change'); await sleep(30); }
      for (const [id, o] of Object.entries(PRE)) {
        sel.value = id; fire(sel, 'change'); await sleep(50);
        const p = sim.geometry.presets.find((x) => x.id === id);
        await runSteps(Math.round(o.days * 144 * 600 / sim.geometry.dt));
        const n = sim.nx * sim.ny;
        const pr = await readback(device, latest['tracer-precip'], n * 4), ac = await readback(device, latest['tracer-accum'], n * 4), q = await readback(device, latest['tracer-0'], n * 4);
        let fin = true, neg = false, pmax = 0, amax = 0, qmax = 0;
        for (let k = 0; k < n; k++) { if (!Number.isFinite(pr[k] + ac[k] + q[k])) fin = false; if (pr[k] < 0 || ac[k] < 0 || q[k] < 0) neg = true; pmax = Math.max(pmax, pr[k]); amax = Math.max(amax, ac[k]); qmax = Math.max(qmax, q[k]); }
        check(`${r} ${id}: rate display (7), moisture on, coupling ${o.coupled}, rain falls (max rate ${pmax.toExponential(2)}, accum ${amax.toFixed(2)}, q ${qmax.toFixed(2)}) after ${o.days} d`,
          sim.mode === 7 && sim.moisture && sim.couplingActive === o.coupled && fin && !neg && pmax > 1e-3 && amax > 0.05 && qmax > 0.2 && sim.gain === p.gain && errors.length === 0);
      }
    }
    if (rsel.value !== 'T42') { rsel.value = 'T42'; fire(rsel, 'change'); await sleep(30); }
    sel.value = 'default'; fire(sel, 'change'); await sleep(50);
  }

  // flat: switch geometry, apply every flat preset (explicit gain honoured), back to the sphere
  $('geometry-select').value = 'flat'; fire($('geometry-select'), 'change'); await sleep(100);
  check('flat: preset menu populated, description line handled', $('preset-select').options.length >= 1,
    `(${[...$('preset-select').options].map(o => o.value).join(', ')})`);
  check('flat: the advanced initial-condition group is hidden (as the test-case select was)', W.getComputedStyle($('ic-group')).display === 'none');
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

  // ── T18: resolution select ──────────────────────────────────────────────────────────────────────────────
  {
    const rsel = $('resolution-select'), sel = $('preset-select');
    const RES = { T42: [128, 64, 600], T63: [256, 96, 400], T85: [256, 128, 300] };
    { // device-limit gating (resolutionFits): defaults fit everything; a 1 MiB binding limit leaves only T42
      const { resolutionFits, RESOLUTIONS: RL } = await import('../src/geometries/sphere.js');
      const DEF = { maxStorageBufferBindingSize: 128 * 2 ** 20, maxBufferSize: 256 * 2 ** 20, maxComputeWorkgroupsPerDimension: 65535, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 };
      const small = { ...DEF, maxStorageBufferBindingSize: 2 ** 20 };
      check('resolution: all fit the WebGPU default limits; a 1 MiB binding limit disables T63 / T85 only; geometry.resolutions carries available flags',
        RL.every(r => resolutionFits(r, DEF).ok) && RL.map(r => resolutionFits(r, small).ok).join() === 'true,false,false'
        && sim.resolutions.every(r => r.available === true) && /MiB/.test(resolutionFits(RL[2], small).reason));
    }
    check('resolution: select visible on the sphere, options T42/T63/T85 (all available here), value T42',
      visible('resolution-select') && [...rsel.options].map(o => o.value).join() === 'T42,T63,T85' && ![...rsel.options].some(o => o.disabled)
      && rsel.value === 'T42' && sim.resolution === 'T42' && sim.nx === 128 && sim.ny === 64);
    // a non-default state: mountain preset, then many hand edits (incl. per-case depth of another case and forcing)
    sel.value = 'mountain'; fire(sel, 'change'); await sleep(50);
    const setv = (id, v, type = 'input') => { $(id).value = v; fire($(id), type); };
    $('case-select').value = 'kelvin'; fire($('case-select'), 'change'); setv('H-slider', 800);
    $('case-select').value = 'ws5'; fire($('case-select'), 'change');
    $('moisture-check').checked = true; fire($('moisture-check'), 'change');
    setv('evap-slider', 0.02); setv('prec-slider', 3); setv('qsat-slider', 1.5); setv('lambda-slider', 300); setv('omega-slider', 1.5);
    setv('sigma-slider', 0.15);
    $('forcing-check').checked = true; fire($('forcing-check'), 'change');
    setv('season-slider', 10); setv('taurad-slider', 5); setv('deltah-slider', 2000);
    $('couple-check').checked = true; fire($('couple-check'), 'change');
    setv('display-select', '9', 'change'); setv('gain-slider', 9);
    setv('view-select', 'map', 'change'); $('smooth-check').checked = true; fire($('smooth-check'), 'change');
    sim.camera.set({ lon: 33, lat: -12, roll: 0, dist: 2.7 });
    const snap = () => JSON.stringify({ tc: sim.testCase, mode: sim.mode, gain: sim.gain, view: sim.view, smooth: sim.smooth, cam: [sim.camera.lon, sim.camera.lat, sim.camera.dist],
      terrain: sim.terrain, moist: sim.moisture, ke: sim.k_evap, kp: sim.k_prec, qs: sim.q_sat, lambda: sim.lambda, omega: sim.geometry.sliders['omega-slider'].value, sigma: sim.sigma,
      forcing: sim.forcing, coupling: sim.couplingActive, kelvinDepth: (sim.geometry.setTestCase('kelvin'), sim.geometry.sliders['H-slider'].value) + (sim.geometry.setTestCase('ws5'), 0),
      scheme: sim.scheme, preset: sel.value,
      ui: [$('case-select').value, $('display-select').value, $('gain-slider').value, $('view-select').value, $('smooth-check').checked, $('terrain-check').checked, $('moisture-check').checked,
        $('evap-slider').value, $('prec-slider').value, $('qsat-slider').value, $('lambda-slider').value, $('omega-slider').value, $('sigma-slider').value, $('forcing-check').checked,
        $('season-slider').value, $('taurad-slider').value, $('deltah-slider').value, $('couple-check').checked, $('speed-slider').value, visible('terrain-check'), visible('couple-check')] });
    const before = snap();
    check('resolution: test state set up (ws5, terrain, moisture, lambda 300, omega 1.5, forcing + coupling on, wind speed, map + smooth, menu custom)',
      sim.testCase === 'ws5' && sim.terrain && sim.lambda === 300 && sim.forcingEnabled && sim.couplingActive && sim.mode === 9 && sim.view === 'map' && sel.value === 'custom');
    await runSteps(40);
    for (const r of ['T63', 'T85', 'T42', 'T85', 'T63']) {
      rsel.value = r; fire(rsel, 'change'); await sleep(30);
      const [nx, ny, dt] = RES[r];
      const after = snap();
      check(`resolution -> ${r}: grid ${sim.nx}x${sim.ny}, dt ${sim.geometry.dt}, t = 0, select shows it, every setting and control kept`,
        sim.resolution === r && rsel.value === r && sim.nx === nx && sim.ny === ny && sim.geometry.dt === dt && sim.step === 0 && after === before && sim.forcingEnabled,
        after === before ? '' : `\n   before ${before}\n   after  ${after}`);
      const unit = $('speed-unit').textContent;
      check(`resolution ${r}: speedScale ${sim.geometry.speedScale}, speed label "${unit}"`, sim.geometry.speedScale === 600 / dt && (r === 'T42' ? unit === 'steps/frame' : unit.includes(`steps of ${dt} s`)));
      await runSteps(Math.round(40 * 600 / dt)); // same model time at every T
      const n = sim.nx * sim.ny, st = await readback(device, latest['state-0'], n * 6 * 4);
      let ok = true, hmin = Infinity; for (let k = 0; k < 3 * n; k++) if (!Number.isFinite(st[k])) ok = false; for (let k = 0; k < n; k++) hmin = Math.min(hmin, st[k]);
      check(`resolution ${r}: 40 T42-steps of model time later finite (h_min ${hmin.toFixed(0)} m), no validation errors`, ok && hmin > 4000 && errors.length === 0);
    }
    // presets at T85 (resolution stays, the presets' checks and the leak check per preset as above)
    rsel.value = 'T85'; fire(rsel, 'change'); await sleep(30);
    for (const pass of [1, 2]) { // second pass: leak check against the first application at T85
      log(`-- presets at T85, pass ${pass} --`);
      for (const p of sim.geometry.presets) {
        await applyAndCheck(p);
        if (sim.resolution !== 'T85' || rsel.value !== 'T85') check(`preset ${p.id} keeps the resolution`, false);
      }
    }
    // 30 switches among resolutions and flat via the controls; the live buffer count returns to its start value
    sel.value = 'default'; fire(sel, 'change'); await sleep(50);
    rsel.value = 'T42'; fire(rsel, 'change'); await sleep(30);
    await runSteps(10);
    const live0 = live.size;
    const seq = ['T63', 'T85', 'flat', 'T42', 'T85', 'flat', 'T63', 'T42'];
    let flatHidden = true, sphereShown = true, comeBack = true;
    for (let k = 0; k < 30; k++) {
      const target = seq[k % seq.length];
      if (target === 'flat') {
        const prev = sim.resolution;
        $('geometry-select').value = 'flat'; fire($('geometry-select'), 'change'); await sleep(20);
        flatHidden &&= !visible('resolution-select') && sim.resolution === null;
        await runSteps(5);
        $('geometry-select').value = 'sphere'; fire($('geometry-select'), 'change'); await sleep(20);
        comeBack &&= sim.resolution === prev && rsel.value === prev; // flat -> sphere returns at the last resolution
      } else { rsel.value = target; fire(rsel, 'change'); await sleep(20); }
      sphereShown &&= visible('resolution-select') && sim.geometry.id === 'sphere';
      await runSteps(5);
    }
    if (sim.resolution !== 'T42') { rsel.value = 'T42'; fire(rsel, 'change'); }
    sel.value = 'default'; fire(sel, 'change'); await sleep(50);
    await runSteps(10);
    check('resolution: hidden on flat, shown on the sphere throughout 30 switches; flat -> sphere comes back at the last resolution', flatHidden && sphereShown && comeBack);
    check(`resolution: no buffer leak over 30 resolution / geometry switches (live ${live.size} vs ${live0})`, live.size === live0);
  }
  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log(`\nRESULT: ${failed ? 'FAIL (' + failed + ')' : 'PASS'}`);
}
main().catch(e => { log('ERROR ' + e.stack); log('RESULT: FAIL'); });
