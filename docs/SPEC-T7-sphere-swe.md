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

Grid-space auxiliaries: psi = lap^-1 zeta, chi = lap^-1 delta (l=0 -> 0); (u, v) from `synthesisUV`; U = u cos(phi), V = v cos(phi); eta = zeta + 2*Omega*mu; KE = (U^2 + V^2) / (2(1 - mu^2)).

Tendencies:
- d zeta/dt = - div(eta * V_vec)
- d delta/dt = + curl(eta * V_vec) - lap( Phi' + Phi_s + KE )     (Phi_s = g*h_s surface topography, 0 unless case 5)
- d Phi'/dt = - PhiBar * delta - div(Phi' * V_vec)

where div(F) and curl(F) of a vector field given on the grid as (F_U, F_V) = (F_lambda cos(phi), F_phi cos(phi)) are computed spectrally by `analysisDivCurl` (already in `sht-cpu.js`; T7b ports it to the GPU). Equivalent form: div F = 1/(a(1-mu^2)) d(F_U)/d lambda + 1/a d(F_V)/d mu; curl F = 1/(a(1-mu^2)) d(F_V)/d lambda - 1/a d(F_U)/d mu.

Per RK4 stage: 3 synthesis (zeta, Phi' to grid; psi/chi -> u,v), pointwise products, then 2 divcurl analyses (eta*V, Phi'*V) + 1 scalar analysis (Phi' + Phi_s + KE), then spectral combination and Laplacian.

Dissipation: apply a per-step spectral integrating-factor filter `c *= exp(-dt * K * (l(l+1)/(T(T+1)))^p)` (p = 4 suggested, K chosen so the e-fold time at l = T is a few hours). Must not touch l = 0 or the l = 1 modes of solid-body rotation noticeably.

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

Exit criteria: tests 1-3 pass with numbers reported. If the case 2 error is not small (say > 1e-3), stop and debug conventions (sign of f, factor 2 in eta, KE definition, divcurl weights); do not proceed to T7b.

## Stage T7b — GPU kernels and scheme

Files: `src/spectral/legendre.wgsl/.js` (add H-table forward with weights w/(1-mu^2)), `src/spectral/sht.wgsl/.js` (GPU `analysisDivCurl`, pointwise tendency kernels), `src/schemes/spectral-swe.js`, `tests/swe-sphere-gpu.html`.

- GPU `analysisDivCurl(enc, UBuf, VBuf, divSpec, curlSpec)`; verify against `createSHTCPU.analysisDivCurl` on random band-limited vector fields to ~1e-5 relative (T=42) before building anything on it.
- Pointwise kernels: build (eta*U, eta*V), (Phi'*U, Phi'*V), (Phi' + Phi_s + KE) from grid zeta, Phi', U, V. Coefficients combining spectral results into d zeta, d delta, d Phi' (including Laplacian and PhiBar*delta).
- RK4 over the spectral state treated as a flat float array. First check whether `src/shaders/blend.wgsl` can be reused as-is on that array (1D dispatch, 4 entry points); if it depends on flat-model structure, write a small `sphere-blend.wgsl` instead and say why.
- Spectral integrating-factor dissipation filter kernel.
- Scheme interface unchanged: `{ tick, readBuf, setCur, destroy }`. The scheme owns its spectral state buffers. After each step it writes grid-space output into `bufs[0]`: block 0 = h (metres), blocks 1-2 = u, v (m/s), block 3 = zeta grid (diagnostic for the renderer; block 3 is the unused "h2" block on the sphere). `readBuf` always returns 0. `setCur(0)` means "(re)initialize spectral state by analysing the grid IC currently in bufs[0]" (this is how `sim.reset()` already calls it); `setCur(1)` is unsupported and should throw or be ignored with a comment.
- Validation: stage-by-stage comparison to the T7a CPU solver (one tendency eval, one RK4 step, 720 steps = 5 days of case 2). Targets: single-step relative diff < 1e-5; case 2 l2(h) after 5 days on GPU < 1e-4. Report actual numbers; the f32 limit is expected to dominate.

## Stage T7c — sphere geometry, render, UI integration

Files: `src/geometries/sphere.js`, `src/shaders/render-sphere.wgsl`, registry entry in `src/geometries/index.js`, small edits to `sim.js`/`main.js`/`index.html`.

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

## Open questions for the user

1. Resolution: T42 (64x128) by default, with T85 as a switch later. OK, or do you want a UI resolution selector in T7c?
2. Is a globe (orthographic) render needed before the tracers, or is the equirectangular map enough until T8?
3. OK to expose real-world units (days, metres) for the sphere while the flat model stays non-dimensional?
