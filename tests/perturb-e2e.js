// End-to-end test of click-to-perturb (T20) and the scenario / advanced-initial-condition UX (T19) on the REAL page
// (index.html?test in an iframe, window.__app = { sim, device }): PointerEvents are dispatched on the canvas.
// The page loop is paused (the test reads the state buffer itself): a click while paused must still show (redraw).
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
    const b = orig(d.label === 'rb' || (d.usage & GPUBufferUsage.MAP_READ) ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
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
  const setSel = (id, v) => { $(id).value = v; fire($(id), 'change'); };
  const canvas = $('canvas');
  const visible = (id) => { const el = $(id); const g = el.closest('label') ?? el; return W.getComputedStyle(g).display !== 'none'; };
  const { pickMap, pickGlobe, perturbGrid, perturbSHT } = await import('../src/perturb.js');
  if ($('pause-btn').textContent !== 'play') $('pause-btn').click();
  await sleep(300);
  const NG = sim.nx * sim.ny;
  const anomaly = async () => (await readback(device, latest[`state-${sim.readBuf}`], NG * 4)).map(x => x - sim.geometry.meanDepth);
  const extremes = (a) => { let mx = -1e9, mn = 1e9; for (const x of a) { mx = Math.max(mx, x); mn = Math.min(mn, x); } return { mx, mn }; };
  const diffMax = (a, b) => a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0);

  // --- pointer helpers: client coordinates of canvas fraction (u, v)
  const at = (u, v) => { const r = canvas.getBoundingClientRect(); return { x: r.left + canvas.clientLeft + u * canvas.clientWidth, y: r.top + canvas.clientTop + v * canvas.clientHeight }; };
  const ptr = (type, p, o = {}) => canvas.dispatchEvent(new W.PointerEvent(type, { bubbles: true, cancelable: true, pointerId: 1, isPrimary: true, pointerType: 'mouse', button: 0, buttons: type === 'pointerup' ? 0 : 1, clientX: p.x, clientY: p.y, ...o }));
  async function click(u, v, { hold = 20, gap = 450, ...o } = {}) { await sleep(gap); /* > DOUBLE_MS: not a double-click with the previous test click */ const p = at(u, v); ptr('pointerdown', p, o); await sleep(hold); ptr('pointerup', p, o); await sleep(60); }
  async function drag(u, v, dx, dy) { const p = at(u, v); ptr('pointerdown', p); await sleep(15); for (let k = 1; k <= 8; k++) { ptr('pointermove', { x: p.x + dx * k / 8, y: p.y + dy * k / 8 }); await sleep(10); } ptr('pointerup', { x: p.x + dx, y: p.y + dy }); await sleep(60); }

  // ================= T19: scenario label, advanced group =================
  const lab = (id) => $(id).closest('label').textContent.replace(/\s+/g, ' ').trim();
  check(`menu label reads 'scenario' (was 'preset'): "${lab('preset-select').slice(0, 20)}"`, /^scenario/.test(lab('preset-select')) && !/preset/i.test($('preset-label').textContent + $('preset-label').title));
  const grp = $('ic-group');
  check("advanced group is a <details> with summary 'advanced: initial conditions', closed by default, shown on the sphere", grp.tagName === 'DETAILS' && grp.querySelector('summary').textContent === 'advanced: initial conditions' && !grp.open && W.getComputedStyle(grp).display !== 'none');
  check("the dropdown inside is labelled 'initial condition' (not 'test case'), tooltip explains it keeps other settings", /^initial condition/.test(lab('case-select')) && /ONLY the starting state/.test($('case-label').title) && /resets/.test($('case-label').title) && !/test case/i.test($('case-label').textContent));
  check("scenario tooltip: whole bundle, resets the run, (custom)", /whole bundle/.test($('preset-label').title) && /resets the run/.test($('preset-label').title) && /\(custom\)/.test($('preset-label').title));
  check('closed group: the select is not rendered (not visible)', !$('case-select').checkVisibility());
  grp.open = true; await sleep(50);
  check('open group: the select is rendered and lists the manual case', $('case-select').checkVisibility() && [...$('case-select').options].some(o => o.value === 'manual' && o.textContent === 'manual (click to perturb)'));
  grp.open = false;
  // changing it by hand -> (custom); a scenario that sets a case updates the dropdown
  setSel('case-select', 'rh4'); await sleep(50);
  check("changing the initial condition by hand marks the scenario '(custom)' and resets to that case", $('preset-select').value === 'custom' && [...$('preset-select').options].some(o => o.textContent === '(custom)') && sim.testCase === 'rh4');
  setSel('preset-select', 'mountain'); await sleep(50);
  check('applying a scenario that sets a test case (mountain: ws5) updates the closed dropdown, scenario shows it, no (custom)', $('case-select').value === 'ws5' && sim.testCase === 'ws5' && $('preset-select').value === 'mountain' && ![...$('preset-select').options].some(o => o.value === 'custom'));
  setSel('preset-select', 'default'); await sleep(50);
  check('default scenario: bump, click-to-perturb off', sim.testCase === 'bump' && !sim.clickPerturb && !$('perturb-check').checked && !visible('perturb-check') === false);

  // ================= T20: UI wiring =================
  check('click to perturb checkbox visible on the sphere, off for bump; amplitude slider hidden; crosshair class off', visible('perturb-check') && !$('perturb-check').checked && !visible('perturb-slider') && !canvas.classList.contains('perturb-on'));
  check('sigma slider visible for bump', visible('sigma-slider'));
  setSel('case-select', 'manual'); await sleep(80);
  check('manual: checkbox on automatically, amplitude slider (default 100, 10..500 step 10) + sigma visible, crosshair cursor, gain 25, display h anomaly',
    sim.testCase === 'manual' && $('perturb-check').checked && sim.clickPerturb && visible('perturb-slider') && $('perturb-slider').value === '100' && $('perturb-slider').min === '10' && $('perturb-slider').max === '500' && $('perturb-slider').step === '10'
    && visible('sigma-slider') && canvas.classList.contains('perturb-on') && W.getComputedStyle(canvas).cursor === 'crosshair' && sim.gain === 25 && sim.mode === 0, `gain ${sim.gain} mode ${sim.mode} cursor ${W.getComputedStyle(canvas).cursor}`);
  check('manual: depth slider shown (5000), terrain none', visible('H-slider') && Math.round(sim.geometry.sliders['H-slider'].value) === 5000 && !sim.terrainInfo);
  $('perturb-slider').value = '100'; fire($('perturb-slider'), 'input');

  // ================= map view =================
  setSel('view-select', 'map'); await sleep(100);
  sim.reset(); await sleep(50);
  let base = await anomaly();
  check('map: manual starts flat', extremes(base).mx < 0.01 && extremes(base).mn > -0.01);
  const sht = perturbSHT(sim.geometry.testCase && 42, sim.ny, sim.nx);
  const expectBump = (lon, lat, amp) => perturbGrid({ nlat: sim.ny, nlon: sim.nx, mu: sht.mu, lon, lat, sigma: sim.sigma, amp });
  const peakAt = (a, sgn = 1) => { let b = -1, k0 = 0; a.forEach((x, k) => { if (sgn * x > b) { b = sgn * x; k0 = k; } }); const j = Math.floor(k0 / sim.nx); return { val: sgn * b, abs: b, lon: 360 * (k0 % sim.nx) / sim.nx, lat: Math.asin(sht.mu[j]) * 180 / Math.PI }; };
  const dist = (p, lon, lat) => Math.hypot(((p.lon - lon + 540) % 360) - 180, p.lat - lat);
  {
    const [u, v] = [0.3, 0.35], want = pickMap(u, v);
    await click(u, v);
    const a = await anomaly(), pk = peakAt(a);
    check(`map click at canvas (${u}, ${v}) = (${want.lon.toFixed(1)}E, ${want.lat.toFixed(1)}): a bump of ~100 m appears there (peak ${pk.val.toFixed(1)} m at ${pk.lon.toFixed(1)}E ${pk.lat.toFixed(1)})`, pk.val > 95 && pk.val < 100 && dist(pk, want.lon, want.lat) < 4 && sim.step === 0);
    const ref = expectBump(want.lon, want.lat, 100); let e = 0; ref.forEach((x, k) => { e = Math.max(e, Math.abs(a[k] - x)); });
    check(`map: the whole field equals the Gaussian at the picked place (max diff ${e.toFixed(2)} m: the removed global mean ~1 m)`, e < 1.5);
    // drag on the map does nothing
    await drag(0.6, 0.5, 60, 20);
    check('map: a drag adds no bump', diffMax(await anomaly(), a) === 0);
    // shift-click: depression
    const b1 = await anomaly();
    await click(0.7, 0.6, { shiftKey: true });
    const a2 = await anomaly(), want2 = pickMap(0.7, 0.6), pk2 = peakAt(a2, -1);
    check(`map: shift-click adds a depression (-${pk2.abs.toFixed(1)} m at ${pk2.lon.toFixed(0)}E ${pk2.lat.toFixed(0)}, expected ${want2.lon.toFixed(0)}E ${want2.lat.toFixed(0)}), the first bump is untouched`, pk2.abs > 95 && dist(pk2, want2.lon, want2.lat) < 4 && peakAt(a2).val > 90);
    // alt-click too; slider amplitude
    $('perturb-slider').value = '250'; fire($('perturb-slider'), 'input');
    check('amplitude readout follows the slider', $('perturb-val').textContent === '250');
    sim.reset(); await sleep(30);
    await click(0.5, 0.5);
    const pk3 = peakAt(await anomaly());
    check(`amplitude 250 m: bump peak ${pk3.val.toFixed(0)} m at the map centre (${pk3.lon.toFixed(0)}E ${pk3.lat.toFixed(0)})`, pk3.val > 235 && pk3.val < 250);
    $('perturb-slider').value = '100'; fire($('perturb-slider'), 'input');
    // map double click: two bumps (no camera reset on the map)
    sim.reset(); await sleep(30);
    await click(0.4, 0.4); await click(0.4, 0.4, { gap: 100 });
    const pk4 = peakAt(await anomaly());
    check(`map: double-click adds two bumps at the same place (peak ${pk4.val.toFixed(0)} m ~ 2 x 99)`, pk4.val > 190 && pk4.val < 200);
    // slow press (mouse), outside the canvas content, right button
    sim.reset(); await sleep(30);
    await click(0.4, 0.4, { hold: 450 });
    await click(0.4, 0.4, { button: 2 });
    check('map: a slow press (450 ms) or a right-button click adds nothing', extremes(await anomaly()).mx < 0.01);
    // paused redraw: the click while paused marked dirty (page redraws); check the sim step did not advance
    check('page loop paused: the state did not step during all this', sim.step === 0);
  }

  // ================= globe view =================
  setSel('view-select', 'globe'); await sleep(100);
  sim.camera.set({ lon: 40, lat: 20, roll: 0, dist: 3.2 }); sim.reset(); await sleep(50);
  {
    check('globe: crosshair cursor with the feature on (camera-view class too)', canvas.classList.contains('perturb-on') && canvas.classList.contains('camera-view') && W.getComputedStyle(canvas).cursor === 'crosshair');
    const [u, v] = [0.5, 0.5];
    await click(u, v);
    const a = await anomaly(), pk = peakAt(a);
    check(`globe: click at the disc centre -> bump at the camera's sub-point (40E, 20): peak ${pk.val.toFixed(1)} m at ${pk.lon.toFixed(1)}E ${pk.lat.toFixed(1)}`, pk.val > 95 && dist(pk, 40, 20) < 4);
    // off-centre click equals pickGlobe
    sim.reset(); await sleep(30);
    const [u2, v2] = [0.62, 0.3], want = pickGlobe(sim.camera.state, u2, v2, 1);
    await click(u2, v2);
    const pk2 = peakAt(await anomaly());
    check(`globe: click at (${u2}, ${v2}) -> ${want.lon.toFixed(1)}E ${want.lat.toFixed(1)} (peak ${pk2.val.toFixed(0)} m at ${pk2.lon.toFixed(0)}E ${pk2.lat.toFixed(0)})`, pk2.val > 95 && dist(pk2, want.lon, want.lat) < 4);
    // click outside the disc (corner) adds nothing
    sim.reset(); await sleep(30);
    await click(0.02, 0.02);
    check('globe: a click in the corner (outside the disc) adds nothing', extremes(await anomaly()).mx < 0.01);
    // drag rotates, adds no bump
    sim.camera.set({ lon: 40, lat: 20, roll: 0, dist: 3.2 });
    const lon0 = sim.camera.lon;
    await drag(0.5, 0.5, 80, 0);
    check(`globe: a drag rotates the camera (lon ${lon0} -> ${sim.camera.lon.toFixed(1)}) and adds no bump`, Math.abs(sim.camera.lon - lon0) > 5 && extremes(await anomaly()).mx < 0.01);
    // wheel still zooms
    const d0 = sim.camera.dist; canvas.dispatchEvent(new W.WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: -200, clientX: at(0.5, 0.5).x, clientY: at(0.5, 0.5).y })); await sleep(30);
    check(`globe: wheel zoom unchanged (dist ${d0} -> ${sim.camera.dist.toFixed(2)})`, sim.camera.dist < d0 && extremes(await anomaly()).mx < 0.01);
    // double click: one bump, camera reset
    sim.camera.set({ lon: 40, lat: 20, roll: 0, dist: 3.2 }); sim.reset(); await sleep(30);
    await click(0.5, 0.5, { hold: 15 }); await click(0.5, 0.5, { hold: 15, gap: 60 });
    const pk3 = peakAt(await anomaly());
    check(`globe: double-click adds ONE bump (peak ${pk3.val.toFixed(0)} m, not 2x) and resets the view (lon ${sim.camera.lon}, lat ${sim.camera.lat})`, pk3.val > 95 && pk3.val < 100 && sim.camera.lon === 0 && sim.camera.lat === 20);
    // two separated clicks: two bumps
    sim.camera.set({ lon: 40, lat: 20, roll: 0, dist: 3.2 }); sim.reset(); await sleep(30);
    const w1 = pickGlobe(sim.camera.state, 0.3, 0.5, 1), w2 = pickGlobe(sim.camera.state, 0.7, 0.5, 1);
    await click(0.3, 0.5); await click(0.7, 0.5);
    const a4 = await anomaly(), near = (w) => { const j = sht.mu.reduce((b, m, k) => Math.abs(Math.asin(m) * 180 / Math.PI - w.lat) < Math.abs(Math.asin(sht.mu[b]) * 180 / Math.PI - w.lat) ? k : b, 0); return a4[j * sim.nx + Math.round(w.lon / 360 * sim.nx) % sim.nx]; };
    check(`globe: two clicks 500 ms apart add two separate bumps (${near(w1).toFixed(0)} m at ${w1.lon.toFixed(0)}E, ${near(w2).toFixed(0)} m at ${w2.lon.toFixed(0)}E)`, near(w1) > 85 && near(w2) > 85 && extremes(a4).mx < 105);
    // negative with shift, touch tap, touch long-press
    sim.reset(); await sleep(30);
    await click(0.5, 0.5, { shiftKey: true });
    check(`globe: shift-click -> depression (${extremes(await anomaly()).mn.toFixed(1)} m)`, extremes(await anomaly()).mn < -95);
    sim.reset(); await sleep(30);
    await click(0.5, 0.5, { pointerType: 'touch' });
    check(`globe: touch tap -> bump (${extremes(await anomaly()).mx.toFixed(1)} m)`, extremes(await anomaly()).mx > 95);
    sim.reset(); await sleep(30);
    await click(0.5, 0.5, { pointerType: 'touch', hold: 600 });
    check(`globe: touch long-press (600 ms) -> depression (${extremes(await anomaly()).mn.toFixed(1)} m)`, extremes(await anomaly()).mn < -95 && extremes(await anomaly()).mx < 1.5); // the removed mean lifts the rest by ~1 m
    // pinch (second pointer) is never a click
    sim.reset(); await sleep(30);
    { const p = at(0.5, 0.5); ptr('pointerdown', p, { pointerType: 'touch', pointerId: 5 }); ptr('pointerdown', { x: p.x + 60, y: p.y }, { pointerType: 'touch', pointerId: 6, isPrimary: false });
      await sleep(30); ptr('pointerup', { x: p.x + 60, y: p.y }, { pointerType: 'touch', pointerId: 6, isPrimary: false }); ptr('pointerup', p, { pointerType: 'touch', pointerId: 5 }); await sleep(60); }
    check('globe: a two-finger touch (pinch) adds nothing', extremes(await anomaly()).mx < 0.01 && extremes(await anomaly()).mn > -0.01);
    // the bump evolves once the sim runs (gravity waves leave): step 144 steps
    sim.reset(); await sleep(30); await click(0.5, 0.5);
    const enc = device.createCommandEncoder(); sim.tick(enc, 72); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone();
    const a5 = await anomaly(), e5 = extremes(a5);
    check(`globe: 12 model hours after the click the bump has dispersed (max ${e5.mx.toFixed(1)} m, min ${e5.mn.toFixed(1)} m: a ring of waves, finite)`, e5.mx < 60 && e5.mx > 1 && a5.every(Number.isFinite));
  }

  // ================= feature off for other cases, flat =================
  setSel('case-select', 'bump'); await sleep(80);
  check('bump case: checkbox auto-off, crosshair gone, amplitude slider hidden, clicks do nothing', !$('perturb-check').checked && !sim.clickPerturb && !canvas.classList.contains('perturb-on') && !visible('perturb-slider'));
  { const before = await anomaly(); await click(0.5, 0.5); check('bump case: a click changes nothing', diffMax(await anomaly(), before) === 0); }
  $('perturb-check').checked = true; fire($('perturb-check'), 'change'); await sleep(50);
  check('checkbox on for the bump case: amplitude + sigma visible, scenario menu unchanged by the checkbox', sim.clickPerturb && visible('perturb-slider') && canvas.classList.contains('perturb-on') && $('perturb-slider').closest('label') && $('preset-select').value === 'custom');
  { const before = await anomaly(); await click(0.5, 0.5); const a = await anomaly(); check(`bump case with the checkbox on: a click adds a bump on top of the running state (max change ${diffMax(a, before).toFixed(0)} m)`, diffMax(a, before) > 90); }
  setSel('preset-select', 'default'); await sleep(80);
  check('applying a scenario turns the mode off again (bump case) and removes (custom)', !sim.clickPerturb && !$('perturb-check').checked && $('preset-select').value === 'default');
  setSel('geometry-select', 'flat'); await sleep(200);
  check('flat: checkbox, amplitude slider and the advanced group are hidden, no crosshair', !visible('perturb-check') && !visible('perturb-slider') && W.getComputedStyle($('ic-group')).display === 'none' && !canvas.classList.contains('perturb-on'));
  setSel('geometry-select', 'sphere'); await sleep(300);
  check('back on the sphere: group shown again (closed), checkbox visible', visible('perturb-check') && W.getComputedStyle($('ic-group')).display !== 'none' && !$('ic-group').open);

  // ================= resolution switch keeps the mode =================
  setSel('case-select', 'manual'); await sleep(80);
  for (const res of ['T63', 'T85', 'T42']) {
    setSel('resolution-select', res); await sleep(200);
    sim.camera.set({ lon: 40, lat: 20, roll: 0, dist: 3.2 });
    const N = sim.nx * sim.ny, st = await readback(device, latest[`state-${sim.readBuf}`], N * 4);
    await click(0.5, 0.5);
    const a = (await readback(device, latest[`state-${sim.readBuf}`], N * 4)).map((x, k) => x - st[k]);
    check(`${res}: after the resolution switch the mode is still on and a click adds a ~100 m bump (max ${extremes(a).mx.toFixed(1)} m)`, sim.clickPerturb && extremes(a).mx > 95 && extremes(a).mx < 100);
  }
  check('no WebGPU validation errors or exceptions', errors.length === 0, errors.slice(0, 3).join(' | '));
  log(failed ? `RESULT: FAIL (${failed})` : 'RESULT: PASS');
}
main().catch((e) => { log('EXCEPTION ' + (e.stack || e)); log('RESULT: FAIL (exception)'); });
