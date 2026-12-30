// Browser test for T10 (sphere globe / shared display code). On one device:
//  1. REGRESSION: the refactored map view (nearest sampling, smooth off) is byte-identical to the T8d
//     render-sphere.wgsl (tests/fixtures/render-sphere-t8d.wgsl) for every display mode.
//  2. The globe's CENTRE pixel equals the map pixel at the same lon/lat (several cameras, roll, all
//     modes; smooth on and off), within 2/255 per channel.
//  3. Date-line seam: no discontinuity across lon 180 (largest neighbour jump along the seam row is
//     not larger than for a camera looking at lon 170).
//  4. Poles: looking straight down at the pole, pixels on rings inside the polar cap do not vary with
//     angle (no star / pinch), both poles, smooth on.
//  5. Edge antialiasing (intermediate values across the limb), background is dark.
//  6. No buffer leaks over 25 flat <-> sphere switches with map <-> globe toggles; no validation errors.
//  7. Informational timing: globe vs map draw cost.
import { createSimulation } from '../src/sim.js';
import { withParams } from '../src/params.js';
import oldMapWGSL from './fixtures/render-sphere-t8d.wgsl?raw';
import { project } from '../src/camera.js';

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
  const target = (w, h) => targets[`${w}x${h}`] ??= device.createTexture({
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
  async function renderSim(sim, w, h) {
    const t = target(w, h);
    const e = device.createCommandEncoder(); sim.redraw(e, t.createView()); device.queue.submit([e.finish()]);
    return readTex(t, w, h);
  }
  const px = (img, w, x, y) => [img[(y * w + x) * 4 + 2], img[(y * w + x) * 4 + 1], img[(y * w + x) * 4]]; // RGB

  const sim = createSimulation(device, FMT, undefined, 'sphere');
  sim.setTestCase('ws5');
  sim.setKEvap(0.05); sim.setQSat(0.3); sim.setKPrec(5); sim.setLambda(0);
  for (let s = 0; s < 480; s += 30) { const e = device.createCommandEncoder(); sim.tick(e, 30); device.queue.submit([e.finish()]); }
  await device.queue.onSubmittedWorkDone();
  log(`state: ws5 after ${sim.step} steps (${sim.simTime / 86400} d), view '${sim.view}', smooth=${sim.smooth}`);
  const MODES = [0, 1, 2, 6, 7, 8];

  // ---- 1. map regression vs the T8d shader
  {
    const mod = device.createShaderModule({ code: withParams(oldMapWGSL) });
    const pipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: mod, entryPoint: 'vs' },
      fragment: { module: mod, entryPoint: 'fs', targets: [{ format: FMT }] } });
    const W = 700, H = 350, t = target(W, H);
    sim.setView('map');
    check('map default is nearest (smooth off)', sim.smooth === false);
    for (const m of MODES) {
      sim.setDisplayMode(m);
      const mine = await renderSim(sim, W, H);
      const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: latest['params'] } },
        { binding: 1, resource: { buffer: latest[`state-${sim.readBuf}`] } },
        { binding: 2, resource: { buffer: sim.tracer.bufs[sim.tracer.cur] } },
        { binding: 3, resource: { buffer: sim.tracer.precip } },
        { binding: 4, resource: { buffer: sim.tracer.accum } } ] });
      const e = device.createCommandEncoder();
      const pass = e.beginRenderPass({ colorAttachments: [{ view: t.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(6); pass.end();
      device.queue.submit([e.finish()]);
      const ref = await readTex(t, W, H);
      let diff = 0, nonflat = new Set();
      for (let i = 0; i < ref.length; i++) { if (ref[i] !== mine[i]) diff++; }
      for (let i = 0; i < ref.length; i += 4 * 97) nonflat.add(ref[i] + ',' + ref[i + 1] + ',' + ref[i + 2]);
      check(`map == T8d shader, mode ${m}`, diff === 0, `${diff} differing bytes of ${ref.length}, ${nonflat.size} distinct sampled colours`);
    }
  }

  // ---- 2. globe centre pixel == map pixel at the same lon/lat
  {
    const MW = 720, MH = 360, GS = 513;
    const spots = [[311, 130, 0], [41, 250, 33], [597, 70, -20], [377, 20, 0], [100, 310, 70], [500, 190, 0]];
    for (const smooth of [true, false]) {
      let worst = 0, n = 0, worstDesc = '';
      for (const m of MODES) {
        sim.setDisplayMode(m);
        sim.setView('map'); sim.setSmooth(smooth);
        const map = await renderSim(sim, MW, MH);
        for (const [i, j, roll] of spots) {
          const lon = (i + 0.5) / MW * 360, lat = 90 - (j + 0.5) / MH * 180;
          sim.setView('globe'); sim.setSmooth(smooth);
          sim.camera.set({ lon, lat, roll, dist: 3.2 });
          const g = await renderSim(sim, GS, GS);
          const a = px(g, GS, 256, 256), b = px(map, MW, i, j);
          const d = Math.max(...a.map((v, k) => Math.abs(v - b[k])));
          n++; if (d > worst) { worst = d; worstDesc = `mode ${m} (${lon.toFixed(2)},${lat.toFixed(2)}) globe ${a} map ${b}`; }
        }
      }
      check(`globe centre == map colour (smooth ${smooth}), ${n} samples`, worst <= 2, `worst ${worst}/255 ${worstDesc}`);
    }
  }

  // ---- 3. seam
  {
    sim.setView('globe'); sim.setSmooth(true); sim.setDisplayMode(0);
    const S = 701, jump = async (lon) => {
      sim.camera.set({ lon, lat: 25, roll: 0, dist: 2.2 });
      const g = await renderSim(sim, S, S);
      let mx = 0, mean = 0;
      for (let x = 1; x < S; x++) { const a = px(g, S, x - 1, 350), b = px(g, S, x, 350); mean += Math.max(...a.map((v, k) => Math.abs(v - b[k]))); mx = Math.max(mx, Math.max(...a.map((v, k) => Math.abs(v - b[k])))); }
      return { mx, mean: mean / S };
    };
    const seam = await jump(180), ref = await jump(160);
    check('no discontinuity at the date line', seam.mx <= Math.max(ref.mx * 1.5, ref.mx + 4), `max jump seam ${seam.mx} vs lon 160: ${ref.mx}`);
    // the seam pixel column maps to the same values from both sides: project lon 179.99 / -179.99 to adjacent pixels
    const cam = { lon: 180, lat: 25, roll: 0, dist: 2.2 };
    const p1 = project(cam, 179.9, 25, 1), p2 = project(cam, -179.9, 25, 1);
    check('lon 179.9 and -179.9 project next to each other', p1 && p2 && Math.abs(p1.x - p2.x) < 0.02);
  }

  // ---- 4. poles
  for (const lat of [90, -90]) {
    for (const m of [0, 1, 6]) {
      sim.setDisplayMode(m); sim.setSmooth(true);
      sim.camera.set({ lon: 0, lat, roll: 0, dist: 1.6 });
      const S = 601, g = await renderSim(sim, S, S);
      // cap half-angle at T42 ~ 1.8 deg; sample rings of 0.9 deg and 1.5 deg around the pole
      let worst = 0;
      for (const rdeg of [0.4, 0.9, 1.5]) {
        // screen radius (px) of the ring: project a point at colatitude rdeg
        const p = project({ lon: 0, lat, roll: 0, dist: 1.6 }, 0, lat > 0 ? 90 - rdeg : -90 + rdeg, 1);
        const rpx = Math.hypot(p.x, p.y) * (S - 1) / 2;
        const vals = [];
        for (let k = 0; k < 24; k++) { const a = (k + 0.5) / 24 * 2 * Math.PI; vals.push(px(g, S, Math.round(300 + rpx * Math.cos(a)), Math.round(300 + rpx * Math.sin(a)))); }
        // exclude graticule pixels (lines of the 12 meridians): compare the median-ish: use max-min of the least-bright 18
        const lum = (c) => c[0] + c[1] + c[2];
        vals.sort((x, y) => lum(x) - lum(y));
        const sub = vals;
        for (let c = 0; c < 3; c++) worst = Math.max(worst, Math.max(...sub.map(v => v[c])) - Math.min(...sub.map(v => v[c])));
      }
      check(`pole ${lat > 0 ? 'N' : 'S'} mode ${m}: no angular variation inside the cap`, worst <= 3, `ring spread ${worst}/255 (rpx for 1.5deg=${(Math.hypot(...Object.values(project({ lon: 0, lat, roll: 0, dist: 1.6 }, 0, lat > 0 ? 88.5 : -88.5, 1))) * 300).toFixed(1)})`);
    }
  }

  // ---- 5. look
  {
    sim.setDisplayMode(0); sim.setSmooth(true);
    sim.camera.set({ lon: 0, lat: 20, roll: 0, dist: 3.2 });
    const S = 600, g = await renderSim(sim, S, S);
    const corner = px(g, S, 2, 2), c = px(g, S, 300, 300);
    check('background is dark', corner.every(v => v < 25), `corner ${corner}`);
    // disc radius = tan(asin(1/3.2))/tan(20deg) * 300 px
    const R = Math.tan(Math.asin(1 / 3.2)) / Math.tan(20 * Math.PI / 180) * 300;
    const row = []; for (let x = 300; x < 600; x++) row.push(px(g, S, x, 300));
    const xe = 300 + Math.round(R); // limb pixel
    const seen = []; for (let x = xe - 3; x <= xe + 3; x++) seen.push(px(g, S, x, 300).join(','));
    check('limb pixels are antialiased (>= 2 intermediate values)', new Set(seen).size >= 4, seen.join(' | '));
    const near = px(g, S, xe + 4, 300), far = px(g, S, xe + 40, 300);
    check('atmosphere glow outside the limb decays into space', near[2] > far[2] * 2 && far[2] < 45, `xe+4 ${near} xe+40 ${far}`);
  }

  // ---- 6. leaks over view toggles and geometry switches
  {
    const s2 = createSimulation(device, FMT);
    const flatBase = live.size;
    s2.setGeometry('sphere'); const sphereBase = live.size;
    s2.setGeometry('flat');
    check('live buffers equal after flat->sphere->flat', live.size === flatBase, `${live.size} vs ${flatBase}`);
    const t = target(700, 350); const counts = [];
    for (let k = 0; k < 25; k++) {
      s2.setGeometry('sphere');
      s2.setView(k % 2 ? 'map' : 'globe');
      for (const v of ['map', 'globe', 'map', 'globe']) {
        s2.setView(v);
        const e = device.createCommandEncoder(); s2.tick(e, 2); s2.render(e, t.createView()); device.queue.submit([e.finish()]);
      }
      counts.push(live.size);
      s2.setGeometry('flat');
      const e = device.createCommandEncoder(); s2.tick(e, 2); s2.render(e, t.createView()); device.queue.submit([e.finish()]);
      counts.push(live.size);
    }
    await device.queue.onSubmittedWorkDone();
    const sph = counts.filter((_, i) => i % 2 === 0), fl = counts.filter((_, i) => i % 2 === 1);
    check('sphere live buffers constant over 25 switches (with view toggles)', sph.every(x => x === sphereBase), `base ${sphereBase} counts ${[...new Set(sph)]}`);
    check('flat live buffers constant over 25 switches', fl.every(x => x === flatBase), `base ${flatBase} counts ${[...new Set(fl)]}`);
    check('flat has no views', s2.views === null && s2.view === null && s2.aspect === 2 || s2.views === null);
    s2.setGeometry('sphere');
    check('sphere defaults to the globe view, 1:1, smooth', s2.view === 'globe' && s2.aspect === 1 && s2.smooth === true && s2.usesCamera);
    s2.setView('map');
    check('map view: 2:1, smooth off, no camera', s2.aspect === 2 && s2.smooth === false && !s2.usesCamera);
    let threw = false; try { s2.setView('nope'); } catch { threw = true; }
    check('unknown view throws', threw);
  }

  // ---- 7. timing (informational): N draws per submit, submit->done
  {
    sim.setDisplayMode(0); sim.setSmooth(true);
    for (const [view, W, H] of [['map', 700, 350], ['globe', 700, 700]]) {
      sim.setView(view); sim.setSmooth(true);
      const t = target(W, H), v = t.createView();
      const run = async (n) => {
        const t0 = performance.now();
        const e = device.createCommandEncoder();
        for (let k = 0; k < n; k++) sim.render(e, v);
        device.queue.submit([e.finish()]);
        await device.queue.onSubmittedWorkDone();
        return (performance.now() - t0) / n;
      };
      await run(20);
      log(`INFO ${view} ${W}x${H} smooth: ${(await run(300)).toFixed(3)} ms/draw (gpu, 300 draws in one submit)`);
    }
    sim.setView('globe'); sim.setSmooth(false);
  }

  // ---- 8. terrain overlay (T17): ON changes pixels at the mountain only, OFF is the default, no terrain -> nothing
  {
    const diffAt = (a, b, w, x, y) => Math.max(...px(a, w, x, y).map((v, k) => Math.abs(v - px(b, w, x, y)[k])));
    const GS = 401, MW = 720, MH = 360;
    sim.setTestCase('ws5'); // h_s: 2000 m cone at lon 270 E, lat 30 N, radius 20 deg
    sim.setDisplayMode(1);
    check('terrain overlay is off by default (sim API)', sim.terrain === false && sim.terrainInfo?.step === 500);
    for (const [view, smooth] of [['globe', true], ['map', false], ['map', true]]) {
      sim.setView(view); sim.setSmooth(smooth);
      const W = view === 'map' ? MW : GS, H = view === 'map' ? MH : GS;
      // pixel at the mountain centre (lon 270, lat 30) and one at the antipode region (lon 90, lat -30)
      let at, away;
      if (view === 'map') { at = [Math.round(0.75 * W), Math.round((90 - 30) / 180 * H)]; away = [Math.round(0.25 * W), Math.round((90 + 30) / 180 * H)]; }
      else { sim.camera.set({ lon: 270, lat: 30, roll: 0, dist: 3.2 }); at = [200, 200]; away = null; }
      sim.setTerrain(false); const off = await renderSim(sim, W, H);
      sim.setTerrain(true);  const on  = await renderSim(sim, W, H);
      sim.setTerrain(false);
      const dAt = diffAt(on, off, W, ...at);
      let msg = `view ${view} smooth ${smooth}: pixel at mountain centre differs by ${dAt}/255`;
      let ok = dAt > 8;
      if (away) { const d = diffAt(on, off, W, ...away); ok = ok && d === 0; msg += `, opposite-side pixel by ${d}`; }
      else {
        sim.camera.set({ lon: 90, lat: -30, roll: 0, dist: 3.2 });
        sim.setTerrain(false); const off2 = await renderSim(sim, W, H);
        sim.setTerrain(true);  const on2  = await renderSim(sim, W, H); sim.setTerrain(false);
        let nd = 0; for (let i = 0; i < off2.length; i++) if (off2[i] !== on2[i]) nd++;
        ok = ok && nd === 0; msg += `, globe facing the opposite side: ${nd} differing bytes of ${off2.length}`;
      }
      // fraction of the image touched stays small (contours + tint, not a full-frame effect)
      let nd = 0; for (let i = 0; i < off.length; i += 4) if (off[i] !== on[i] || off[i + 1] !== on[i + 1] || off[i + 2] !== on[i + 2]) nd++;
      msg += `, ${(100 * nd / (W * H)).toFixed(1)}% of pixels changed`;
      check(`terrain overlay on vs off (${view}, smooth ${smooth})`, ok && nd > 0 && nd < 0.4 * W * H, msg);
    }
    // a case without topography: the flag is ignored (info null, nothing drawn even with terrain forced on)
    sim.setTestCase('rh4'); sim.setDisplayMode(1);
    check('no-terrain case reports no terrainInfo', sim.terrainInfo === null);
    for (const view of ['globe', 'map']) {
      sim.setView(view); sim.setSmooth(true);
      sim.camera.set({ lon: 270, lat: 30, roll: 0, dist: 3.2 });
      const W = view === 'map' ? MW : GS, H = view === 'map' ? MH : GS;
      sim.setTerrain(false); const off = await renderSim(sim, W, H);
      sim.setTerrain(true);  const on  = await renderSim(sim, W, H); sim.setTerrain(false);
      let nd = 0; for (let i = 0; i < off.length; i++) if (off[i] !== on[i]) nd++;
      check(`no overlay for a test case without terrain (${view})`, nd === 0, `${nd} differing bytes`);
    }
    sim.setTestCase('ws5'); sim.setView('globe'); sim.setSmooth(false);
  }

  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log('\nRESULT: ' + (failed ? `FAIL (${failed})` : 'PASS'));
}
main().catch((e) => { log('ERROR ' + e.stack); log('RESULT: FAIL (exception)'); });
