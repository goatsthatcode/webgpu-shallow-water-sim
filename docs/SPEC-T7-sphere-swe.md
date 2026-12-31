# T7 spec: sphere geometry + spectral shallow-water solver

Status: DRAFT for review. Replaces the single T7 line in `PLAN-spherical.md` with T7a/T7b/T7c.
Formulas below are from memory of the standard literature (Williamson et al. 1992; Hack & Jakob 1992; Jakob et al. 1993). **Every sign and factor must be verified by the tests listed, not trusted.** If a test contradicts this document, the test wins and the document gets corrected.

## Scope

- Single-layer shallow water on the sphere, vorticity-divergence form, spectral transform method, explicit RK4 in time.
- Out of scope (later tasks): two-layer physics, tracer/precipitation on the sphere (T8), thermal forcing/beta-plane analogues, globe (orthographic) rendering, semi-implicit stepping.
- Flat geometry must stay bit-exact (`npm run test:flat`) at every step.

## Why explicit RK4 first (not semi-implicit leapfrog)

At T42 (a = 6.371e6 m, c = sqrt(gH) ~ 280 m/s) the fastest gravity wave has omega_max = c*sqrt(L(L+1))/a ~ 1.9e-3 /s. RK4's imaginary-axis limit omega*dt <= 2.83 gives dt <= ~1500 s. dt = 600 s is comfortably stable, needs no Robert-Asselin filter, and the stepper is the same structure as the existing flat RK4. Semi-implicit (larger dt) is a possible later optimization, not part of T7.

## Equations (a = radius, Omega = rotation, mu = sin(phi), Phi = g*h)

State (spectral, triangular truncation T): zeta, delta, Phi' where Phi = PhiBar + Phi' (PhiBar = constant mean geopotential). Keeping the perturbation Phi' avoids f32 cancellation on the GPU.
*[Corrected in T7a]* Phi is the geopotential of the **fluid depth**, Phi = g h* with h* = h - h_s (h = free-surface height, which is what the Williamson ICs specify). So the IC is Phi = g (h - h_s) and the output height is h = (PhiBar + Phi')/g + h_s. T7a uses PhiBar = area mean of the initial Phi (so Phi'_00 = 0 at t = 0 and |Phi'| is as small as possible), not g*h0; e.g. WS2 PhiBar = 23172.165 m^2/s^2.

Grid-space auxiliaries: psi = lap^-1 zeta, chi = lap^-1 delta (l=0 -> 0); (u, v) from `synthesisUV`; U = u cos(phi), V = v cos(phi); eta = zeta + f; KE = (U^2 + V^2) / (2(1 - mu^2)) = (u^2 + v^2)/2.
*[Corrected in T7a]* f = 2*Omega*mu only for the standard orientation. Williamson case 2 with alpha != 0 is steady only with the **rotated** Coriolis parameter f = 2*Omega*(-cos(lambda) cos(phi) sin(alpha) + sin(phi) cos(alpha)) (Williamson et al. 1992 define it so). With f = 2*Omega*mu the alpha = pi/4 run gives l2(h) = 0.25 after 5 days. Consequence: f must be a full **grid field** (nlat x nlon), not a per-row value (affects T7b kernels and the T7c `metricBuf` f(j) idea).

Tendencies:
- d zeta/dt = - div(eta * V_vec)
- d delta/dt = + curl(eta * V_vec) - lap( Phi' + Phi_s + KE )     (Phi_s = g*h_s surface topography, 0 unless case 5)
- d Phi'/dt = - PhiBar * delta - div(Phi' * V_vec)

where div(F) and curl(F) are computed spectrally by `analysisDivCurl` (already in `sht-cpu.js`; T7b ports it to the GPU). *[Corrected in T7a]* `analysisDivCurl(Flambda, Fphi)` takes the **physical** components on the grid (e.g. eta*u, eta*v, NOT eta*U, eta*V) and multiplies by cos(phi) internally to form (F_U, F_V) = (F_lambda cos(phi), F_phi cos(phi)). Equivalent form: div F = 1/(a(1-mu^2)) d(F_U)/d lambda + 1/a d(F_V)/d mu; curl F = 1/(a(1-mu^2)) d(F_V)/d lambda - 1/a d(F_U)/d mu.

Per RK4 stage: 3 synthesis (zeta, Phi' to grid; psi/chi -> u,v), pointwise products, then 2 divcurl analyses (eta*V, Phi'*V) + 1 scalar analysis (Phi' + Phi_s + KE), then spectral combination and Laplacian. (T7a analyses only KE and adds Phi' + Phi_s in spectral space, since both are already spectral: identical result, one fewer round trip of Phi'; recommended for the GPU too.)

Verified in T7a (tests decide): the three tendency equations above, the sign of f and factor 2 in eta, KE = (u^2+v^2)/2, the div/curl formulas, and the coupling d Phi'/dt = -PhiBar delta - div(Phi' V) are all correct as written; the only errors were the rotated f for WS2 and the ambiguous analysisDivCurl input and Phi (depth vs. free surface) definitions, fixed above.

Dissipation: apply a per-step spectral integrating-factor filter `c *= exp(-dt * K * (l(l+1)/(T(T+1)))^p)` (p = 4 suggested, K chosen so the e-fold time at l = T is a few hours). Must not touch l = 0 or the l = 1 modes of solid-body rotation noticeably.
T7a choice: p = 4, K = 1/(3 h), applied to zeta, delta, Phi' once per step after the full RK4 update (operator split, not inside the stages). 3 h was chosen a priori as roughly the advective time across one T42 grid interval (~313 km at ~30 m/s); not tuned. Per-step factor at l = 1: 1 - 8.4e-14; at l = T: 0.94596.

Conservation notes useful for tests: total mass is the (l=0, m=0) coefficient of Phi' (tendency must be exactly 0 up to roundoff, because div has no l=0 part); energy and enstrophy drift slowly only through truncation/filter.

## Constants and units

SI units: a = 6.37122e6 m, Omega = 7.292e-5 /s, g = 9.80616 m/s^2. Geometry has its own time step `dt = 600` s. This needs a small generic change: `DT` is currently a module constant in `src/params.js` and `sim.simTime` uses it. Add `geometry.dt` (flat = 0.4, so flat stays bit-exact) and read it from there. The UI "t" display for the sphere should show model time (days).

## Stage T7a — CPU float64 reference solver (no GPU, no UI)

Files: `src/spectral/swe-sphere-cpu.js`, `tests/swe-sphere.test.mjs`. Builds on `createSHTCPU`.

Deliverables and tests (all runnable under plain `node`):
1. **Linear gravity-wave dispersion.** Initialize a single Y_l^m in Phi' with zeta = delta = 0, PhiBar given, nonlinear terms off (or amplitude tiny). Check oscillation frequency omega^2 = PhiBar * l(l+1)/a^2 (at Omega = 0; and the rotating Poincare/Rossby-Haurwitz-type frequencies for Omega != 0 as a stretch goal). This validates the sign of the gravity coupling.
2. **Williamson test case 2** (steady geostrophic flow), alpha = 0 and alpha = pi/4: u0 = 2*pi*a/(12 days), g*h0 = 2.94e4 m^2/s^2. IC and analytic solution:
   `u = u0 (cos a cos phi + sin a cos lambda sin phi)`, `v = -u0 sin a sin lambda`,
   `g h = g h0 - (a*Omega*u0 + u0^2/2) * (-cos lambda cos phi sin a + sin phi cos a)^2`.
   Run 5 days at T42 (dt = 600 s). Report normalized l1, l2, linf height errors vs the IC. Target (not tuned-to): l2(h) < 1e-5 in float64. Report actual numbers honestly.
3. **Williamson test case 5** (flow over an isolated mountain): u0 = 20 m/s, h0 = 5960 m, alpha = 0, mountain h_s0 = 2000 m, R = pi/9, centre (lambda_c, phi_c) = (3*pi/2, pi/6), h_s = h_s0 (1 - r/R), r = min(R, sqrt((lambda-lambda_c)^2 + (phi-phi_c)^2)). No analytic solution. Checks: mass conservation (relative drift < 1e-10 in f64), energy/enstrophy drift reported, stable for 15 days, and a saved CPU snapshot of h at day 15 (compact: coarse samples + norms) for later GPU comparison.
4. A function-level API that T7b can mirror kernel by kernel: `tendency(state) -> dstate`, `rk4Step(state, dt)`, `makeIC(caseId)`, `diagnostics(state)`. Expose per-stage intermediates in tests so the GPU port can be compared stage by stage, not only end-to-end.

T7a results (`node tests/swe-sphere.test.mjs`, ~50 s, all pass):
- Gravity waves (Omega = 0, linear, one-step map): measured phase per step equals the RK4 prediction for omega^2 = PhiBar l(l+1)/a^2 to <= 1e-13 at dt = 600 s for (l,m) = (1,0),(2,1),(10,5),(42,0),(42,42); at dt = 10 s the measured omega matches the exact one to <= 5.4e-10; no growth, no leakage. Nonlinear model with a 1e-6 Y_4^2 bump: zero-crossing omega 1.203554e-4 vs exact 1.203555e-4 (rel 9.6e-7). Rotating (stretch, tendency level): d zeta/dt = i 2 Omega m/(l(l+1)) zeta (Rossby-Haurwitz) and the curl(fV) coupling into delta at l+-1 match analytic coefficients to ~1e-14.
- WS2, T42, dt = 600 s, 5 days, normalized (l1, l2, linf) of h: filter on: alpha=0 (7.46e-10, 8.76e-10, 1.91e-9), alpha=pi/4 (7.46e-10, 8.76e-10, 1.91e-9) — entirely the del^8 filter acting on the l=2 part of h; filter off: alpha=0 (9.3e-16, 1.4e-15, 7.0e-15), alpha=pi/4 (2.1e-15, 2.7e-15, 9.3e-15).
- WS5, 15 days, filter on: stable; mass drift exactly 0 in c_00 (by construction) and 7.6e-15 by grid quadrature; energy drift -1.25e-6, potential-enstrophy drift -9.85e-5; day-15 h in [5032.63, 5953.68] m. Filter off (informational): also stable, energy -1.8e-8, enstrophy -4.5e-7, h in [5030.78, 5953.72]. Day-15 snapshot (256 h samples + norms + low-order Phi' coefficients): `tests/swe-sphere-ws5-day15.json`.

Exit criteria: tests 1-3 pass with numbers reported. If the case 2 error is not small (say > 1e-3), stop and debug conventions (sign of f, factor 2 in eta, KE definition, divcurl weights); do not proceed to T7b.

## Stage T7b — GPU kernels and scheme

Files: `src/spectral/legendre.wgsl/.js` (add H-table forward with weights w/(1-mu^2)), `src/spectral/sht.wgsl/.js` (GPU `analysisDivCurl`, pointwise tendency kernels), `src/schemes/spectral-swe.js`, `tests/swe-sphere-gpu.html`.

- GPU `analysisDivCurl(enc, UBuf, VBuf, divSpec, curlSpec)`; verify against `createSHTCPU.analysisDivCurl` on random band-limited vector fields to ~1e-5 relative (T=42) before building anything on it.
- Pointwise kernels: build (eta*U, eta*V), (Phi'*U, Phi'*V), (Phi' + Phi_s + KE) from grid zeta, Phi', U, V. Coefficients combining spectral results into d zeta, d delta, d Phi' (including Laplacian and PhiBar*delta).
- RK4 over the spectral state treated as a flat float array. First check whether `src/shaders/blend.wgsl` can be reused as-is on that array (1D dispatch, 4 entry points); if it depends on flat-model structure, write a small `sphere-blend.wgsl` instead and say why.
- Spectral integrating-factor dissipation filter kernel.
- Scheme interface unchanged: `{ tick, readBuf, setCur, destroy }`. The scheme owns its spectral state buffers. After each step it writes grid-space output into `bufs[0]`: block 0 = h (metres), blocks 1-2 = u, v (m/s), block 3 = zeta grid (diagnostic for the renderer; block 3 is the unused "h2" block on the sphere). `readBuf` always returns 0. `setCur(0)` means "(re)initialize spectral state by analysing the grid IC currently in bufs[0]" (this is how `sim.reset()` already calls it); `setCur(1)` is unsupported and should throw or be ignored with a comment.
- Validation: stage-by-stage comparison to the T7a CPU solver (one tendency eval, one RK4 step, 720 steps = 5 days of case 2). Targets: single-step relative diff < 1e-5; case 2 l2(h) after 5 days on GPU < 1e-4. Report actual numbers; the f32 limit is expected to dominate.

*[Corrected in T7b]*
- `setCur(0)` input convention: the grid IC in `bufs[0]` is block 0 = free-surface h (m), 1 = u, 2 = v, **block 4 = h_s (m), block 5 = f (1/s, full grid)**. h_s and the (possibly rotated) f cannot be derived from h, u, v, so the geometry's `uploadIC` must write them; the scheme never writes blocks 4-5 (it writes 0-3 after every tick and after `setCur(0)`). `sim.js` does not call `setCur` after building a scheme, so the scheme also initializes itself from `bufs[0]` in its constructor.
- WebGPU allows only 8 storage buffers per shader stage by default (the Apple adapter here reports 10, phones typically 8). The kernels therefore use packed buffers: (Pbar, H) interleaved table, one constants buffer (per-row weights + per-coefficient Laplacian / inverse / filter / m), one work buffer [stage A | stage B | RK4 acc | debug], one case buffer [Phi_s spectral | PhiBar]; max 6 storage bindings per entry point.
- `blend.wgsl` is not reused: it is bound to the flat Params uniform (length width*height*6, flat dt). Instead of a separate sphere-blend.wgsl, the RK4 stage combination is fused into the spectral tendency kernel (one thread per coefficient already holds the tendency), and the filter into the final stage. This saves 4 dispatches and 4 state passes per step.
- Actual per-stage pipeline (5 dispatches): fused inverse Legendre (psi/chi via lap^-1, u, v, zeta, Phi' written straight into the FFT spectrum layout, so no pack/unpack) -> one inverse FFT over 4*nlat rows -> pointwise (eta u, eta v, Phi' u, Phi' v, KE) -> one forward FFT over 5*nlat rows -> fused forward Legendre (div/curl with weights w/(a cos phi) = cos(phi) * w/(a(1-mu^2)), i.e. the cos(phi) premultiply is folded into the weight; north/south even-odd folding; tendency; RK4 update). The stage-1 synthesis reuses the previous step's end-of-step synthesis, which is also what the output kernel reads. **20 dispatches per step, one compute pass per tick, +1 output dispatch per tick.**
- The < 1e-5 single-tendency target cannot be met in f32 for two quantities, and both misses are physical cancellations, not bugs. (1) d delta/dt in balanced flow is a residual about 1/40 of curl(eta V) and lap(KE + Phi' + Phi_s); its error relative to those terms is 7e-7. (2) div(eta V) on a near-zonal state: f32 FFT roundoff leaks the large zonal-mean part into the m > 0 bins at about 1e-7. State-level diffs after one RK4 step are about 1e-6.

T7b results (`tests/swe-sphere-gpu.html`, headless Chrome for Testing 152, Apple metal-3 adapter, T42 64x128, dt = 600 s, filter K = 1/(3 h), p = 4; RESULT: PASS, 71 gated checks, no WebGPU validation errors). Diffs are max|GPU - CPU| / max|CPU| per field:
- Building blocks: `legendre.forwardH` 3.0e-7. `sht.analysisDivCurl`: div 1.3e-6 / curl 2.6e-7 on (u, v) = synthesisUV(random psi, chi); 4.3e-7 / 2.6e-7 on random band-limited scalar u, v.
- IC analysis (`setCur(0)`) vs CPU `fromGrid`: PhiBar 2.1e-7 (WS2 pi/4) and 1.6e-7 (WS5); zeta / Phi' / Phi_s spectra 1.3e-7 to 1.0e-6; delta 2.5e-7 of max|zeta|; output h 4.3e-7.
- One tendency, stage by stage (same f32-rounded state on both sides). Grid u, v, zeta, Phi', products and KE: 1.3e-7 to 7.8e-7. WS5 day-1 state: divEta 4.1e-6, curlEta 6.3e-7, divPhi 6.1e-7, keSpec 1.9e-7, d zeta/dt 4.1e-6, **d delta/dt 3.3e-5** (7.4e-7 of its terms), d Phi'/dt 7.0e-7. WS5 t=0 + 1e-3 perturbation: **divEta = d zeta/dt 2.0e-5**, **d delta/dt 1.1e-5**, others <= 8.3e-7.
- One RK4 step: k1..k4 3.3e-5 to 6.1e-5 (day 1) and 1.0e-5 to 1.9e-5 (perturbed). These are dominated by the two quantities above; term-relative they are 2e-6 to 5e-6. Stage states s3, s4: 2.2e-6 to 9.7e-6. **State after one filtered step: 8.5e-7 (day 1), 5.8e-6 (perturbed).**
- WS2, 720 steps through `scheme.tick`, normalized (l1, l2, linf) of h vs the analytic IC. alpha = 0: (1.10e-7, 1.24e-7, 1.76e-7). alpha = pi/4: (2.30e-7, 2.55e-7, 5.04e-7). The t = 0 error after the f32 IC analysis alone is already l2 8.6e-8 / 2.4e-7, so 5 days add almost nothing.
- WS5, 15 days on the GPU: stable. Day-15 h in [5032.629, 5953.684] (CPU [5032.630, 5953.685]); mean 5637.3519 (CPU 5637.3529); l2 5643.2922 (CPU 5643.2933). The 256 snapshot samples differ from the CPU by at most 0.0095 m (rms 0.0025 m). Mass drift by grid quadrature of the f32 output is at most 3.6e-9; spectral Phi'_00 stays exactly 0.
- Performance (Apple GPU here; phones will be several times slower): 0.136-0.150 ms per step throughput (300 steps per submission), 0.3-0.4 ms median per-tick latency for one submit plus `onSubmittedWorkDone`. Per dispatch: forward FFT (5 fields) 9.0 us, inverse FFT (4 fields) 8.5, inverse Legendre 10.7, fused forward Legendre/tendency/RK4 9.2, pointwise 3.0, output 3.7. Two changes cut the step from 193 to about 145 us: the fwd_tend latitude sum is split over 4 lanes with even/odd folding (17.6 to 9.2 us), and `createFFT` gained an opt-in `wg` option, which the SWE sets to n/2 = 64 (default 256 unchanged for other callers; identical arithmetic).

## Stage T7c — sphere geometry, render, UI integration

Files: `src/geometries/sphere.js`, `src/shaders/render-sphere.wgsl`, registry entry in `src/geometries/index.js`, small edits to `sim.js`/`main.js`/`index.html`.

- T7b notes for T7c: register `'spectral-swe': (device, ctx) => createSpectralSWE(device, { ...ctx, T, dt })` from `src/schemes/spectral-swe.js`. `uploadIC` must write blocks 0, 1, 2, 4 (h_s, 0 if none) and 5 (f grid: 2 Omega sin(phi), or the rotated f for WS2 alpha != 0); block 3 = 0. The renderer reads h from block 0 and zeta from block 3. The `metricBuf` f(j) is NOT used by the scheme (f is a grid field from block 5). `readBuf` is always 0 and `bufs[1]` is unused (the tracer is off on the sphere). One `tick(encoder, substeps)` records a single compute pass.
- `createSphereGeometry(device)`: T = 42, nlat = 64, nlon = 128 (make T a constant at the top of the file so T85 / 128x256 is a one-line change). `nx = nlon`, `ny = nlat`, `wrapY = false`, `dt = 600`, `schemes = { 'spectral-swe': ... }`, `defaultScheme = 'spectral-swe'`, `metricBuf` = per row (a, a*cos(phi_j)... fill as documented), `supportsTracer: false`, `disabledControls` = the sliders that do not apply (beta, A_eq, tau, H2, g', layer mode, evap controls, ...).
- IC selection: a "test case" control visible only for the sphere: WS2, WS5, plus a Gaussian height bump (so there is something to poke at). `createState()` returns an `uploadIC` that writes the chosen case's grid fields (h, u, v; zeta block zero) into bufs[0]; the scheme analyses it on `setCur(0)`.
- `sim.js`: skip `tracer.tick` when `geometry.supportsTracer === false`; use `geometry.dt`. Hide or disable display modes that do not apply (tracer, two-layer modes). `main.js` time readout in model days for the sphere.
- `render-sphere.wgsl`: equirectangular map of the (lambda, phi) grid, north at top (row j=0 is south, so flip). Nearest Gaussian row via `j = clamp(round(((phi + pi/2)/pi)*nlat - 0.5), 0, nlat-1)` (Gaussian latitudes are near-uniform; document the approximation). Modes: 0 = h anomaly relative to the case's mean depth, 1 = zeta from block 3, 2 = raw h. Use fixed physical scale constants so default gain is readable; tune on case 5.
- Done when: switching flat <-> sphere in the UI works both directions, flat `test:flat` is still bit-exact after switching back (add a check or manual note), no GPU validation errors, WS2 looks steady, WS5 develops the mountain wave train, and the UI is documented in README (T9).

## Model / delegation recommendation

- T7a: strongest available model (conventions/sign debugging is the risk).
- T7b: strong model; has a CPU oracle, so the work is mostly mechanical but kernel-heavy.
- T7c: Sonnet is fine; it is integration work with the flat regression test as a safety net.
- Each stage ends in a review by the lead before the next starts, and a commit.

## Decisions (from user review)

1. Resolution: T42 (64x128 grid, 8192 cells) default, chosen to be lighter than the current flat 256x256 (65536 cells) so it runs well on phones. T is a single constant per geometry; T21 (32x64) is the fallback if profiling on a phone demands it, and T85 (128x256) is a possible desktop option later. A UI resolution selector is NOT in scope. *[Superseded by T18: T42 / T63 / T85 are selectable at run time, see "T18 results".]*
2. Equirectangular lat-lon map is enough for now; globe/orthographic projection comes later. Correct handling of the spherical harmonics matters more than the projection.
3. The sphere uses SI units because the Williamson benchmarks are defined in SI. The flat model stays non-dimensional and unchanged in T7 (changing it would break the bit-exact snapshot and every README recipe). A display-only unit mapping for flat can be considered later.
4. Models: Opus for T7a and T7b, Sonnet for T7c.

## T18 results: run-time resolution (T42 / T63 / T85)

Implementation: `src/geometries/sphere.js` `RESOLUTIONS` (T42 64x128 dt 600 s, default; T63 96x256 dt 400 s; T85 128x256 dt 300 s),
`createSphereGeometry(device, { resolution, carry })`, `geometry.resolutions` (with `available` / `reason` from `resolutionFits(res, device.limits)`),
`geometry.resolution`, `geometry.speedScale = 600 / dt`, `geometry.carryState()`; `sim.setResolution(id)` shares build / teardown with
`setGeometry` but keeps the user's choices; `main.js` / `index.html` `resolution` select (hidden on flat through `hiddenControls`). The
scheme, transforms, renderers, tracer and forcing were already written for general (T, nlat, nlon) and needed no change: the IC
module, `sphereGrid` / row table, display shaders (true Gaussian latitudes from the metric buffer) and `buildPhiEqSpec` (cache key
`T/nlat/nlon/a`) are all parameterised; ICs are defined in physical units (radii in radians or metres, not grid cells). T63 needs
nlon = 256 because the FFT is power-of-two only (3T+1 = 190). The T42 path is bit-identical: `npm run test:flat` bit-exact, and the
hashes / numbers printed by `tracer-gpu`, `moisture-toggle`, `swe-sphere-gpu`, `forcing-gpu`, `latent-gpu`, `globe-gpu`, `geometry-switch`,
`forcing-sim`, `sphere-presets`, `flat-demos` are identical before and after (only timing lines differ).

**Stability (GPU, production scheme, largest dt that stays finite with max|u| < 400 m/s).** Cases: WS5 15 d, Galewsky and its two-jet
variant 12 d (through the roll-up), RH4 15 d, Kelvin (500 m) 8 d, a 10 km-deep bump (the H slider maximum: fastest gravity waves) 5 d,
and a forced solstice spin-up from rest (5000 m, DeltaH 3000 m, tau_rad 10 d, tau_drag 20 d) for 60 d, which reaches 51.7 m/s jets.
Scan steps 25-150 s near the limits.

| | WS5 | Galewsky | two jets | RH4 | 10 km bump | forced 52 m/s | Kelvin | chosen dt | margin |
|---|---|---|---|---|---|---|---|---|---|
| T42 | 1500-1800 | 1250-1300 | 1200-1250 | 1200-1500 | 1350-1400 | 1800-2100 | > 2400 | 600 | 2.0 |
| T63 | 1000-1200 | 800-825 | 800-825 | 900-1000 | > 875 | > 1200 | > 1200 | 400 | 2.0 |
| T85 | 800-900 | 575-600 | 575-600 | 600-700 | > 600 | 800-900 | > 900 | 300 | 1.9 |

The Galewsky jets bind at every T (1225 / 812 / 587 s, ratio 2.09 between T42 and T85, close to the expected sqrt(T(T+1)) ratio
2.01). The bump limit matches the RK4 imaginary-axis bound 2.83 a / (c sqrt(T(T+1))) with c = sqrt(g 10 km) = 313 m/s: 1355 / 907 / 674 s
predicted, 1350-1400 measured at T42. dt = 600 / 400 / 300 s keeps the T42 margin (~2x) at every resolution; 400 and 300 divide a day
(216 / 288 steps). Margin covers what the UI can add on top (latent heating, omega up to its slider maximum) as it did at T42.

**Filter.** The filter `exp(-dt K (l(l+1)/(T(T+1)))^p)` is a rate per unit time at the truncation limit, so with K = 1/(3 h) the highest
resolved wavenumber e-folds in 3 h at every T and every dt (per-step factors 0.9460 / 0.9636 / 0.9726 at T42 / T63 / T85). No code change.
A fixed physical wavenumber is damped (T_low (T_low+1) / (T (T+1)))^4 times less at higher T (e.g. l = 42 at T85: 0.0037 of its T42
rate), i.e. the filter stays scale-selective. Alternative tested: scaling K with T (e-folding 3 h x 42/T, the "advective time across one
grid interval" argument) is worse against the T170 reference at both T63 and T85 (Galewsky day 6 vorticity l2 0.262 vs 0.230 at T63,
0.183 vs 0.149 at T85; WS5 day 15 0.0195 vs 0.0165 at T85) because it also damps the resolved roll-up; switching the filter off lets
grid-scale noise build up (Galewsky: 4-7% of the vorticity variance in l > 0.8 T against 0.7-0.9% with the filter). Decision: keep 3 h.

**Convergence** (GPU f32, reference T170 = 256x512 at dt 150 s, compared on each model's own grid after truncating the reference
spectrum to T; h from Phi' + Phi_s, normalised Williamson l1 / l2 / linf):

| | T42 | T63 | T85 |
|---|---|---|---|
| WS2 alpha 0, 5 d, l2(h) vs analytic (f32 floor) | 1.24e-7 | 2.34e-7 | 1.69e-7 |
| WS2 alpha pi/4, 5 d, l2(h) vs analytic | 2.55e-7 | 2.18e-7 | 3.73e-7 |
| WS2 alpha pi/4, 1 d, l2(h), CPU f64 (filter on) | 8.8e-10 (5 d) | 7.1e-12 | 6.6e-13 |
| WS5 day 15: l2(h) vs T170 | 1.64e-4 | 4.97e-5 | 2.57e-5 |
| WS5 day 15: l2(zeta) vs T170 | 4.90e-2 | 2.59e-2 | 1.65e-2 |
| WS5 day 15: GPU vs CPU f64 at the same T, l2(h) (max abs dh) | 4.4e-7 (0.010 m) | 3.3e-7 (0.0046 m) | 1.9e-7 (0.0040 m) |
| WS5 day 15, CPU f64: energy / potential enstrophy drift | -1.25e-6 / -9.9e-5 | -1.34e-7 / -2.6e-5 | -3.1e-8 / -1.2e-5 |
| WS5 day 1, CPU f64: l2(h) vs T85 (on the T42 grid) | 2.7e-5 | 4.1e-6 | - |
| Galewsky day 6: l2(h) vs T170 | 4.59e-3 | 7.38e-4 | 2.72e-4 |
| Galewsky day 6: l2(zeta) vs T170 | 0.664 | 0.230 | 0.149 |
| Galewsky day 6: enstrophy 0.5 <zeta^2> (T170: 3.52e-10 s^-2) | 2.73e-10 | 3.15e-10 | 3.32e-10 |
| Galewsky day 6: max abs zeta (T170: 1.56e-4 /s) | 1.08e-4 | 1.23e-4 | 1.34e-4 |
| RH4 day 1 / 3 / 7: l2(h) vs T170 | 1.7e-6 / 8.5e-5 / 4.8e-3 | 3.1e-7 / 2.7e-5 / 2.3e-3 | 1.8e-7 / 1.0e-5 / 1.2e-3 |
| Kelvin (500 m) crest speed, days 1-4 (T170: 74.82 m/s) | 74.52 m/s | 74.80 m/s | 74.81 m/s |
| Williamson 1 (tracer, alpha pi/4, 12 d), l2 without / with fixer; mass drift with fixer | 0.258 / 0.286; 6e-6 | 0.083 / 0.098; 1.3e-5 | 0.055 / 0.066; 9.8e-6 |

WS2 is at the f32 floor at every T on the GPU (the CPU f64 error, which is pure filter, drops by 100x per step in T). WS5 and Galewsky
converge (WS5 h roughly like T^-2.6). RH4's error grows exponentially in time at every T (Rossby-Haurwitz wave 4 is unstable, Thuburn &
Li 2000): at day 1 it is at the f32 floor, later the differences are set by when the instability, seeded at round-off level, takes
over, so the day-7 numbers are not a truncation-error measure. The Kelvin speed is converged; its +6.9% over sqrt(gH) = 70.0 m/s is the
physics of the case (crest tracking of a finite bump on a rotating sphere), not resolution. Tracer mass with the global fixer is
conserved to f32 summation level at all T (fixer off: 6.7e-2 / 2.6e-2 / 2.0e-2 drift).

Screenshots (Galewsky day 6, vorticity, gain 2; map and globe): T42 shows three broad, pixelated crests; T63 and T85 show the same
three crests at the same longitudes, with the westernmost rolled up into a tight curl and thin trailing filaments that T42 cannot
represent (on the globe at T85 a distinct spiral with a hooked filament; at T42 a smooth S-shaped band). WS5 day 15 (vorticity): T42 and
T85 show the same wave train; T85 is smoother and the outer terrain contour (50 m) is round where T42's ripples (truncated cone).

**WebGPU limits.** Per-resolution needs from `sphereResourceNeeds` (largest single buffer = the interleaved P/H Legendre table,
2 ntri nlat floats): T42 0.46 MiB (1.9 MiB of per-geometry buffers in total), T63 1.52 MiB (5.6 MiB), T85 3.65 MiB (9.4 MiB); even T170
would need only 28.7 MiB. Largest workgroup count per dimension 320 / 480 / 640 (FFT rows 5 nlat), FFT workgroup size 64 / 128 / 128,
fwd_tend workgroup storage 3.5 KiB, FFT 4 KiB, at most 7 storage buffers per stage. All within the WebGPU defaults that phones expose
(128 MiB per binding, 256 MiB per buffer, 65535 workgroups, 256 invocations, 16 KiB workgroup storage, 8 storage buffers); this machine's
device (default limits requested) reports exactly those defaults, its adapter 4 GiB. No extra limits are requested. `resolutionFits`
disables an option (shown "unavailable" with the reason) if a device ever reports less.

**Performance** (Apple M-series GPU, Chrome for Testing 152 headless, `createSimulation` production path, 600 steps with GPU
timestamps around the simulation passes, Galewsky case for unforced, rest + equinox forcing for forced; preset speed 4 = 4 / 6 / 8 steps
per submit):

| ms per step (GPU) | dry | moisture | forcing | moisture + forcing (coupled) |
|---|---|---|---|---|
| T42 | 0.13 | 0.15 | 0.12 | 0.16 |
| T63 | 0.23 | 0.31 | 0.23 | 0.32 |
| T85 | 0.35 | 0.46 | 0.37 | 0.50 |

Wall clock over the same 600 steps (one queue-idle wait at the end) agrees within 5%, except the very first (cold) T42 run, whose GPU
figure 0.20 ms includes clock ramp-up (its wall figure, 0.13 ms, is in the table). Per model day: 19 / 50 / 104 ms (dry), i.e. about
50 / 20 / 10 model days per wall second at full load. The per-step cost grows 2.7x from T42 to T85 against 8x in operation count: T42
does not fill this GPU (20 dispatches per step, each 3-11 us). Moisture costs 0.02 / 0.08 / 0.11 ms per step. Likely (not profiled per dispatch) the tracer's `cs_reduce`, a
single-workgroup reduction over all cells that scales with the grid without using more of the GPU; a two-level reduction (like the
mean(P) pass) would be the cheap optimisation if needed. Forcing adds one dispatch (< 0.02 ms). Phone extrapolation (NOT measured): with a phone GPU 5-10x slower, T85
dry would be 2-4 ms per step and 16-30 ms of GPU time per frame at speed 4; T42 stays the default.

**Tests added** (all pass): `swe-sphere-gpu.html` section 8 (T63 / T85: IC analysis, one RK4 step, WS5 day 1 vs CPU f64, mass drift,
WS2 5 d, timing); `sphere-presets.html` resolution section (visibility, every setting kept over 5 switches, all 12 presets at T85 twice
with leak check, 30 switches among resolutions and flat with no leak); `tracer-gpu.html` section 7 (T63 / T85 one step vs CPU, W1 with and
without fixer, quiescent budget); `forcing-gpu.html` section 8 (T63 / T85 forced step and 1 day vs CPU, Phi'_00 = 0);
`forcing.test.mjs` 2b (Phi_eq' at T63 / T85: layout, normalisation, low-order agreement with T42); `swe-sphere.test.mjs` 4 (T63 / T85
WS2, mass, 1-day WS5 convergence); `sphere-ic.test.mjs` (every case at T63 / T85 consistent with T42).

