// Browser test for T16 (colour palettes; src/palettes.js, docs/SPEC-T16-palettes.md). On one device:
//  1. REGRESSION: with the default palette the flat shader, the sphere map and the globe (terrain overlay, sun marker, grid,
//     smooth on/off, all modes) are byte-identical to the pre-T16 shaders (tests/fixtures/render-*-t16.wgsl = HEAD of T17/T13b).
//  2. Every palette: the globe's centre pixel equals the map pixel at the same lon/lat (all modes; also with terrain + sun on).
//  3. Every palette: rendered colours lie on the CPU palette curve (src/palettes.js) within 3/255, flat and map, signed and
//     sequential modes (so the WGSL tables are the JS tables); non-default palettes differ from the default image.
//  4. A palette change never alters the simulation: state hashes after identical runs equal (flat and sphere).
//  5. The palette survives reset, geometry and resolution switches.
//  6. No buffer leaks over 25 palette changes + geometry switches; unknown palette throws; no WebGPU validation errors.
import { createSimulation } from '../src/sim.js';
import { PALETTES, paletteColor } from '../src/palettes.js';
import { fnv1a } from './flat-cases.js';
import flatFixture from './fixtures/render-flat-t16.wgsl?raw';
import mapFixture from './fixtures/render-sphere-full-t16.wgsl?raw';
import globeFixture from './fixtures/render-globe-full-t16.wgsl?raw';
import { withParams } from '../src/params.js';

const out = document.getElementById('out');
const log = (s) => { out.textContent += s + '\n'; };
let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };

const live = new Set(), latest = {};
function hook(device) {
  const orig = device.createBuffer.bind(device);
  device.createBuffer = (d) => {
    const b = orig(d.label === 'rb' ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
    const bd = b.destroy.bind(b);
    b.destroy = () => { live.delete(b); bd(); };
    live.add(b); if (d.label) latest[d.label] = b;
    return b;
  };
}

async function main() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  hook(device);
  const FMT = 'bgra8unorm';

  const targets = {};
  const target = (w, h, k = '') => targets[`${w}x${h}${k}`] ??= device.createTexture({
    size: [w, h], format: FMT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  async function readTex(tex, w, h) {
    const bpr = Math.ceil(w * 4 / 256) * 256;
    const stage = device.createBuffer({ label: 'rb', size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: stage, bytesPerRow: bpr }, [w, h]);
    device.queue.submit([enc.finish()]);
    await stage.mapAsync(GPUMapMode.READ);
    const raw = new Uint8Array(stage.getMappedRange().slice(0));
    stage.unmap(); stage.destroy();
    const o = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) o.set(raw.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
    return o; // BGRA
  }
  async function readBuf(buf, bytes) {
    const stage = device.createBuffer({ label: 'rb', size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, stage, 0, bytes);
    device.queue.submit([enc.finish()]);
    await stage.mapAsync(GPUMapMode.READ);
    const o = new Float32Array(stage.getMappedRange().slice(0));
    stage.unmap(); stage.destroy();
    return o;
  }
  async function renderSim(sim, w, h) {
    const t = target(w, h);
    const e = device.createCommandEncoder(); sim.redraw(e, t.createView()); device.queue.submit([e.finish()]);
    return readTex(t, w, h);
  }
  const px = (img, w, x, y) => [img[(y * w + x) * 4 + 2], img[(y * w + x) * 4 + 1], img[(y * w + x) * 4]]; // RGB
  const stepN = async (sim, n, per = 30, hook2) => {
    for (let s = 0; s < n; s += per) { const e = device.createCommandEncoder(); sim.tick(e, Math.min(per, n - s)); device.queue.submit([e.finish()]); if (hook2) hook2(s); }
    await device.queue.onSubmittedWorkDone();
  };

  // fixture pass: pre-T16 shader on the same buffers as sim's current frame (call right after renderSim: params + view uniform are staged)
  function fixtureImage(wgsl, sim, withView, w, h) {
    const mod = device.createShaderModule({ code: withParams(wgsl) });
    const pipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: mod, entryPoint: 'vs' },
      fragment: { module: mod, entryPoint: 'fs', targets: [{ format: FMT }] } });
    const entries = [
      { binding: 0, resource: { buffer: latest['params'] } },
      { binding: 1, resource: { buffer: latest[`state-${sim.readBuf}`] } },
      { binding: 2, resource: { buffer: sim.tracer.bufs[sim.tracer.cur] } },
      { binding: 3, resource: { buffer: sim.tracer.precip } },
      { binding: 4, resource: { buffer: sim.tracer.accum } }];
    if (withView) entries.push({ binding: 5, resource: { buffer: latest['render-view'] } }, { binding: 6, resource: { buffer: latest['metric'] } });
    const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
    const t = target(w, h, 'fx');
    const e = device.createCommandEncoder();
    const pass = e.beginRenderPass({ colorAttachments: [{ view: t.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(6); pass.end();
    device.queue.submit([e.finish()]);
    return readTex(t, w, h);
  }
  const diffBytes = (a, b) => { let d = 0; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++; return d; };
  const distinct = (img, stride = 4 * 53) => { const s = new Set(); for (let i = 0; i < img.length; i += stride) s.add(img[i] + ',' + img[i + 1] + ',' + img[i + 2]); return s.size; };

  // ---- flat sim
  const flat = createSimulation(device, FMT);
  flat.setKEvap(0.05); flat.setQSat(0.5); flat.setKPrec(2);
  await stepN(flat, 200, 10);
  log(`flat after ${flat.step} steps, palette '${flat.palette}'`);
  check("default palette id is 'default'", flat.palette === 'default');

  // ---- 1a. flat default vs pre-T16 shader
  for (const m of [0, 1, 2, 4, 5, 6, 7, 8]) {
    flat.setDisplayMode(m);
    const mine = await renderSim(flat, 512, 512);
    const ref = await fixtureImage(flatFixture, flat, false, 512, 512);
    check(`flat default == pre-T16 shader, mode ${m}`, diffBytes(mine, ref) === 0, `${diffBytes(mine, ref)} differing bytes, ${distinct(ref)} colours`);
  }

  // ---- sphere sim (WS5, moisture, terrain, point sun)
  const sim = createSimulation(device, FMT, undefined, 'sphere');
  sim.setTestCase('ws5');
  sim.setKEvap(0.05); sim.setQSat(0.3); sim.setKPrec(5); sim.setLambda(0);
  await stepN(sim, 480);
  sim.setForcingEnabled(true); sim.setForcingMode('point-sun'); sim.setSubsolarLon(300); sim.setDeclination(20);
  sim.setTerrain(true);
  log(`sphere: ws5 after ${sim.step} steps, terrain ${sim.terrain}, forcing point-sun on`);
  const SMODES = [0, 1, 2, 6, 7, 8, 9, 10];

  // ---- 1b/1c. map and globe default vs pre-T16 shaders (terrain overlay + sun marker + grid on)
  for (const smooth of [false, true]) {
    sim.setSmooth(smooth);
    for (const m of SMODES) {
      sim.setDisplayMode(m);
      sim.setView('map');
      let mine = await renderSim(sim, 720, 360);
      let ref = await fixtureImage(mapFixture, sim, true, 720, 360);
      check(`map default == pre-T16 shader, smooth ${smooth}, mode ${m}`, diffBytes(mine, ref) === 0, `${diffBytes(mine, ref)} differing bytes, ${distinct(ref)} colours`);
      sim.setView('globe'); sim.camera.set({ lon: 280, lat: 25, roll: 0, dist: 2.4 });
      mine = await renderSim(sim, 400, 400);
      ref = await fixtureImage(globeFixture, sim, true, 400, 400);
      check(`globe default == pre-T16 shader, smooth ${smooth}, mode ${m}`, diffBytes(mine, ref) === 0, `${diffBytes(mine, ref)} differing bytes, ${distinct(ref)} colours`);
    }
  }
  sim.setSmooth(false);

  // ---- 2. every palette: globe centre == map pixel
  {
    const MW = 720, MH = 360, GS = 513;
    const spots = [[311, 130, 0], [41, 250, 33], [597, 70, -20], [100, 310, 70]];
    for (const p of PALETTES) {
      sim.setPalette(p.id);
      let worst = 0, n = 0, desc = '';
      for (const [overlay, list] of [[false, spots], [true, spots.slice(0, 2)]]) {
        sim.setTerrain(overlay); sim.setForcingEnabled(overlay);
        for (const m of (overlay ? [0, 7] : SMODES)) {
          sim.setDisplayMode(m); sim.setView('map'); sim.setSmooth(true);
          const map = await renderSim(sim, MW, MH);
          for (const [i, j, roll] of list) {
            const lon = (i + 0.5) / MW * 360, lat = 90 - (j + 0.5) / MH * 180;
            sim.setView('globe'); sim.setSmooth(true);
            sim.camera.set({ lon, lat, roll, dist: 3.2 });
            const g = await renderSim(sim, GS, GS);
            const a = px(g, GS, 256, 256), b = px(map, MW, i, j);
            const d = Math.max(...a.map((v, k) => Math.abs(v - b[k])));
            n++; if (d > worst) { worst = d; desc = `mode ${m} (${lon.toFixed(1)},${lat.toFixed(1)}) overlay ${overlay} globe ${a} map ${b}`; }
          }
        }
      }
      check(`palette ${p.id}: globe centre == map colour, ${n} samples`, worst <= 2, `worst ${worst}/255 ${desc}`);
    }
    sim.setTerrain(true); sim.setForcingEnabled(true);
  }

  // ---- 3. rendered colours lie on the CPU palette curve
  async function curveCheck(label, s, w, h, mode, tmin, tmax, view) {
    if (view) s.setView(view);
    s.setDisplayMode(mode);
    const img = await renderSim(s, w, h);
    const byP = {};
    for (const p of PALETTES) {
      s.setPalette(p.id);
      const im = await renderSim(s, w, h);
      const curve = Array.from({ length: 1001 }, (_, k) => paletteColor(p.id, tmin + (tmax - tmin) * k / 1000, mode).map(v => v * 255));
      let bad = 0, n = 0, worst = 0;
      for (let y = 0; y < h; y += 7) for (let x = 0; x < w; x += 7) {
        if (view && [x, y].some(v => v % 60 < 3 || v % 60 > 57)) continue; // map graticule (every 30 deg = 60 px)
        const c = px(im, w, x, y);
        let best = 1e9;
        for (const q of curve) best = Math.min(best, Math.max(Math.abs(q[0] - c[0]), Math.abs(q[1] - c[1]), Math.abs(q[2] - c[2])));
        n++; worst = Math.max(worst, best); if (best > 3) bad++;
      }
      byP[p.id] = im;
      check(`${label}, palette ${p.id}: colours on the CPU curve`, bad === 0 && n > 1000, `${bad}/${n} off, worst ${worst.toFixed(1)}/255, ${distinct(im)} colours`);
      if (!p.legacy) check(`${label}, palette ${p.id}: differs from the default image`, diffBytes(im, byP.default) > 0.3 * im.length / 4);
    }
    s.setPalette('default');
  }
  flat.setPalette('default'); flat.setGain(40);
  await curveCheck('flat mode 1 (vorticity, signed)', flat, 400, 400, 1, -1, 1);
  await curveCheck('flat mode 7 (precip rate, sequential)', flat, 400, 400, 7, 0, 1);
  await curveCheck('flat mode 6 (moisture q)', flat, 400, 400, 6, -1, 1); // gain 40 here: the flat vorticity is small
  sim.setTerrain(false); sim.setForcingEnabled(false);
  sim.setSmooth(true);
  await curveCheck('map mode 1 (vorticity, signed)', sim, 720, 360, 1, -1, 1, 'map');
  await curveCheck('map mode 9 (wind speed, sequential)', sim, 720, 360, 9, 0, 1, 'map');
  await curveCheck('map mode 10 (zonal wind, signed)', sim, 720, 360, 10, -1, 1, 'map');

  // ---- 4. palette never changes the simulation
  {
    const hashFlat = async (cycle) => {
      const s = createSimulation(device, FMT);
      s.setKEvap(0.05); s.setQSat(0.5); s.setKPrec(2);
      const t = target(256, 256);
      await stepN(s, 120, 10, (k) => { if (cycle) { s.setPalette(PALETTES[(k / 10) % PALETTES.length | 0].id); const e = device.createCommandEncoder(); s.render(e, t.createView()); device.queue.submit([e.finish()]); } });
      return fnv1a(await readBuf(latest[`state-${s.readBuf}`], s.nx * s.ny * 6 * 4));
    };
    const a = await hashFlat(false), b = await hashFlat(true);
    check('flat: state hash identical with palette changes during the run', a === b, `${a} vs ${b}`);
    const hashSphere = async (cycle) => {
      const s = createSimulation(device, FMT, undefined, 'sphere');
      s.setTestCase('ws5'); s.setKEvap(0.05); s.setQSat(0.3); s.setKPrec(5);
      const t = target(400, 400);
      await stepN(s, 120, 20, (k) => { if (cycle) { s.setPalette(PALETTES[(k / 20) % PALETTES.length | 0].id); const e = device.createCommandEncoder(); s.render(e, t.createView()); device.queue.submit([e.finish()]); } });
      return fnv1a(await readBuf(latest[`state-${s.readBuf}`], s.nx * s.ny * 6 * 4));
    };
    const c = await hashSphere(false), d = await hashSphere(true);
    check('sphere: state hash identical with palette changes during the run', c === d, `${c} vs ${d}`);
  }

  // ---- 5. persistence
  {
    const s = createSimulation(device, FMT, undefined, 'sphere');
    s.setTestCase('ws5'); s.setPalette('inferno');
    s.reset(); check('palette survives reset', s.palette === 'inferno');
    s.setGeometry('flat'); check('palette survives sphere -> flat', s.palette === 'inferno');
    const im = await renderSim(s, 256, 256), s2 = createSimulation(device, FMT); s2.setPalette('default');
    check('flat renders with the kept palette (not default)', diffBytes(im, await renderSim(s2, 256, 256)) > 0);
    s.setGeometry('sphere'); check('palette survives flat -> sphere', s.palette === 'inferno');
    s.setResolution('T63'); check('palette survives resolution switch', s.palette === 'inferno');
    s.setResolution('T42'); check('palette survives resolution switch back', s.palette === 'inferno');
    let threw = false; try { s.setPalette('nope'); } catch { threw = true; }
    check('unknown palette throws and leaves the choice', threw && s.palette === 'inferno');
  }

  // ---- 6. leaks
  {
    const s = createSimulation(device, FMT);
    const base = live.size; const counts = [];
    const t = target(700, 350);
    for (let k = 0; k < 25; k++) {
      s.setGeometry(k % 2 ? 'flat' : 'sphere');
      for (const p of PALETTES) {
        s.setPalette(p.id);
        const e = device.createCommandEncoder(); s.tick(e, 1); s.render(e, t.createView()); device.queue.submit([e.finish()]);
      }
      if (k % 2) counts.push(live.size);
    }
    s.setGeometry('flat');
    check('no buffer leaks over 25 geometry switches x 6 palettes', live.size === base && new Set(counts).size === 1, `base ${base}, now ${live.size}, per-cycle ${[...new Set(counts)]}`);
  }
  await device.queue.onSubmittedWorkDone();
  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log('\nRESULT: ' + (failed ? `FAIL (${failed})` : 'PASS'));
}
main().catch((e) => { log('ERROR ' + e.stack); log('RESULT: FAIL (exception)'); });
