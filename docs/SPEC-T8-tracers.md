# T8 spec: moisture tracer and precipitation, both geometries, with latent-heating feedback

Status: DRAFT (design decisions by the lead, informed by user answers). Replaces the vague T8 line in `PLAN-spherical.md`.

User-reported problems with the current tracer (flat only): (1) moisture smears out, (2) precipitation cannot be seen, (3) evaporation is unrealistic. User-selected scope: **also add latent-heating feedback** onto the flow.

## Hard constraints

- Flat SWE fields must stay **bit-exact** in `npm run test:flat` through every stage. The flat *tracer* hashes will change intentionally in T8a/T8b (new advection, new physics). The only permitted snapshot regeneration is of the tracer entries, and only after verifying all SWE-field hashes (h1,u1,v1,h2,u2,v2) are identical before vs after; report it explicitly. Feedback coefficient defaults to 0 so this holds in T8d.
- The validated sphere solver must keep passing its GPU test page (`tests/swe-sphere-gpu.html`) and node tests. With feedback = 0 its outputs must be unchanged.
- Must stay cheap enough for a phone (T42 sphere = 8192 cells; flat = 65536 cells).
- Geometry-specific behaviour lives in geometry objects, not `if (id === ...)` checks.

## Design decisions

1. **One advection scheme for both geometries: semi-Lagrangian with quasi-monotone cubic interpolation.**
   - Unconditionally stable, so the CFL clamp (which silently slows fast flow) goes away; far less diffusive than first-order upwind; handles the poles on the sphere without a polar filter.
   - Departure point by a midpoint (two-iteration) trajectory using the layer-1 velocity. Flat: torus wrap, dx = 1. Sphere: trajectory on the sphere (rotate in 3D Cartesian or use great-circle displacement; do NOT integrate lat/lon naively near the poles), interpolation on the Gaussian lat-lon grid with longitude periodic and pole-crossing handled by continuing across the pole (row beyond the northernmost row = mirror row shifted by pi in longitude; same in the south).
   - Quasi-monotone: clamp the interpolated value to [min, max] of the four surrounding corner values (ECMWF-style) so no new extrema (no negative moisture, no Gibbs ringing).
   - Not exactly conservative; acceptable for a visual moisture tracer. Report mass drift in tests and say so.
2. **Physics (shared formulation, parameters per geometry):**
   - Saturation specific humidity depends on a temperature proxy: `q_sat(x) = q_sat0 * exp(gamma * Tproxy(x))`, Clausius-Clapeyron-like. Flat: Tproxy from the same equilibrium-profile idea the flat model already uses (warm equator, cold poles; use `-cos(2*pi*j/ny)` shape consistent with `h_eq`, or from h anomaly if that is cheap and stable — decide and justify). Sphere: Tproxy = cos(latitude)-based warm tropics (optionally plus a small h-anomaly term).
   - Evaporation (bulk formula): `E = k_evap * max(0, q_sat - q)` over ocean (everywhere for now) — moisture relaxes toward saturation at the surface, so the tropics fill up and it can't run away or run dry unphysically. Replaces the fixed zonal `e_evap * max(0, -cos)` profile. Keep the UI slider (re-labelled `k_evap`).
   - Precipitation: `P = k_prec * max(0, q - RH_crit * q_sat)` with `RH_crit` ~ 0.9 (parameter, default fixed constant is fine). Removed from q at the same rate. Because q_sat is cold at high latitudes, moist air advected poleward rains out there naturally.
   - Precip rate P is written to its **own buffer** each tick (units: q per unit time) so it can be displayed and used for feedback.
3. **Display:** new display mode "precipitation rate" (and keep "tracer q"). Both geometries' render shaders get it; normalize sensibly (fixed scale constants with default gain readable). Optionally an accumulated-precip mode if cheap (second buffer) — nice-to-have, report if skipped.
4. **Latent-heating feedback (T8d):** precipitation is a mass/heat source for the active layer: `dh/dt += lambda * (P - mean(P))` (flat: layer 1 `h1`; sphere: `Phi'` with `g*lambda`), `lambda` = "latent heating" slider, default 0. Subtracting the global (area-weighted) mean makes it a pure redistribution so the mean depth is not secularly drifting (stands in for radiative cooling). P is lagged one tracer step. Sphere: add the analysis of `lambda*P` to the Phi' tendency with the (l=0,m=0) coefficient dropped (exactly mass neutral); flat: a small mean-reduction kernel (single workgroup) producing mean(P) in a uniform/storage buffer, read by the LF and RK4 shaders. Must be integrated in all three schemes (LF, RK4, spectral). Stability: report behaviour at a few lambda values and pick a slider max that stays stable.

## Stages

- **T8a — advection (Opus).** Semi-Lagrangian quasi-monotone advection for flat (replacing `tracer.wgsl` upwind) and a sphere tracer (new `tracer-sphere.wgsl` or shared WGSL with a geometry-selected include). Remove the CFL clamp. Sphere geometry gets `supportsTracer: true`; sim.js ticks the tracer on the sphere (decide per-substep vs once per tick; document); render-sphere gets the tracer display mode (mode 6) and the moisture sliders become visible there. Physics in T8a = the *existing* evap/precip formulas (so advection is judged in isolation). Tests: node reference of the interpolation/trajectory math (flat + sphere incl. pole crossing); solid-body-rotation advection of a Gaussian blob / cosine bell around the sphere (Williamson case 1, alpha = 0 and pi/4 and pi/2 so it crosses the poles) with measured l2 error and extrema (no new extrema); flat translation test; frame cost. Flat SWE bit-exact; regenerate tracer snapshot entries only per the rule above.

  *[T8a notes]* Files: `src/tracer-sl-cpu.js` (float64 reference + sphere row table), `src/shaders/tracer.wgsl` (flat), `src/shaders/tracer-sphere.wgsl`, `src/tracer-state.js` (kernel/constants from `geometry.tracer = { wgsl, rateScale, radius, table }`, binding 5 = table), `tests/tracer.test.mjs` (node), `tests/tracer-cases.js`, `tests/tracer-gpu.html`.
  - Sphere trajectories: great-circle rotation `P cos(th) - V̂ sin(th)` of the 3D position, velocities interpolated bilinearly as Cartesian vectors. Gaussian-row cubic (non-uniform in latitude), rows -2..nlat+1 via pole continuation (row table).
  - Limiter detail added: fractions within 1e-4 of a grid line are snapped onto it, and a point on a grid line is bounded by every cell containing it. Without it, zonal (grid-aligned) flow let f32 vs f64 rounding pick the limiter's neighbour row (W1 alpha = 0 mass drift +1.5% CPU vs -5.8% GPU).
  - Tick: per substep on both geometries (`scheme.tick(enc, 1)` + tracer). Reasons: the sphere scheme writes grid u, v only at the end of a tick; results are independent of frame chunking (verified bit-identical, 120x1 vs 4x30); the explicit precip sink needs small k*dt. Sphere rates are per model hour (rateScale 1/3600).
  - Results (T42, dt = 600 s, one revolution, CPU f64 = GPU f32 to |dl2| < 1e-4): W1 l2 0.297 / 0.258 / 0.294 (alpha 0, pi/4, pi/2), min 0, max 633 / 709 / 648 of 1000, mass +1.5% / +6.7% / +5.0%. Errors are dominated by the clamp eroding the peak at Courant ~0.07 (without the clamp l2 ~0.21, mass < 1%, but undershoot to -45). Flat Gaussian translation (sigma 6, 2 crossings): l2 0.083, peak 0.86 (old upwind 0.85 and 0.11).
  - Cost (Apple GPU): flat step 31 us (upwind 8.5 us), sphere step 16 us; sphere frame (2 steps + render) 0.65 -> 0.71 ms.
- **T8b — physics + precip field (Sonnet).** `q_sat(T)`, bulk evaporation, precipitation with RH_crit, precipitation-rate buffer, both geometries. Tests: box-model checks (single cell relaxes to q_sat; precipitation only above RH_crit*q_sat; q >= 0), global moisture budget (sum E - sum P vs d/dt sum q) within tolerance on a quiescent flow.
  *[T8b notes]* Files: `src/tracer-physics.js` (constants, Tproxy, `moistureSources`, `finishStep` = fixer + sources, float64), `src/shaders/tracer-post.wgsl` (`cs_reduce` single workgroup + `cs_apply`), `src/tracer-state.js` (3 dispatches per tick; exposes `precip`, `diag`), `geometry.tracer.rowInfo` (per-row Gaussian weight + Tproxy). Advection kernels are now advection-only.
  - `q_sat = q_sat0 exp(GAMMA T)`, GAMMA = 1 (equator/pole 7.4x), T = -cos(2 pi j/ny) flat, cos(2 phi) sphere (identical shape). `E = k_evap max(0, q_sat - q)`, `P = k_prec max(0, q - RH_CRIT q_sat)`, RH_CRIT = 0.9, applied in the limited form (k dt capped at 1) after the fixer. Sliders: k_evap 0..0.05 (default 0.01), k_prec default 2, q_sat0 unchanged; rates per model time (flat) / per model hour (sphere). Display (render shaders) still normalises by `Params.q_sat`, which sim.js now sets to q_sat0 exp(GAMMA) (equatorial q_sat).
  - Precip buffer unit: q per slider time unit (flat per model time, sphere per model hour) = dP / (dt rateScale). `diag` = [pre, post, scale, 0].
  - Mass fixer: multiplicative, area-weighted (Gaussian weights; plain sum on flat), `sim.setMassFixer(bool)`. W1 mass drift (GPU f32): +1.5% / +6.7% / +5.0% -> 1.3e-5 / 6e-6 / 1.2e-5; l2 0.297/0.258/0.294 -> 0.303/0.286/0.312; max 633/709/648 -> 624/665/617 (fixer only scales down here); min stays 0.
- **T8c — display + UI (Sonnet).** Precip-rate display mode, slider labels/ranges (`k_evap`, `k_prec`, `q_sat0`/`RH_crit` if exposed), visible on both geometries, README snippets deferred to T9.
- **T8d — latent-heating feedback (Opus).** As described above, in LF, RK4 and spectral schemes, behind `lambda` (default 0). Tests: lambda = 0 leaves flat SWE bit-exact and sphere GPU page passing; lambda > 0 conserves mean h/Phi'_00 (to roundoff), stays stable over long runs, and produces a visible circulation response to a localized moisture source (qualitative screenshot).

Each stage ends with lead review and a commit.

## Decision log

- **T8a review (lead + user):** Williamson 1 on the T42 sphere gives l2 ~0.26-0.30 and mass drift +1.5% to +6.7% (flat translation is much better than the old upwind: peak 0.86 vs 0.11). Cause: at Courant ~0.07 semi-Lagrangian re-interpolates every step (diffusive) and the quasi-monotone limiter clips peaks. **Decision: accept for now (option 3).** T8b adds a moisture budget diagnostic and a cheap global mass fixer on the advection step. Revisit later if filaments still look too smeared.

## Deferred: tracer-physics improvement backlog (later iteration)

- Better sphere advection accuracy: longer/decoupled tracer time step, or a conservative flux-form (finite-volume) scheme with polar handling; a less peak-clipping limiter (e.g. positivity-only plus mass fixer, or a shape-preserving limiter with a relaxed bound).
- Unify tracer display mapping between flat and sphere.
- Evaporation over land/ocean masks and surface-flux dependence on wind speed.
- Humidity-dependent precipitation efficiency, re-evaporation of falling rain, and a proper moist-static-energy / heating profile instead of a layer mass source.
- Vertical structure (two-layer tracer, moisture in the lower layer with convergence-driven precipitation).
- Phone performance profiling of the tracer pass.
