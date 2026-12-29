# Plan: switchable geometry, spectral solver, spherical simulation

Status: draft. Source of truth for the Stage 8+ work. Update checkboxes as tasks land.

## Goals

1. Add **geometry** as a third switchable axis (alongside scheme and layer mode): `flat` (existing doubly-periodic torus) and `sphere`.
2. Add a **spectral shallow-water solver on the sphere** (spherical harmonics: longitude FFT + Legendre transform, vorticity-divergence form).
3. Fix the precipitation tracers on both geometries.
4. **Hard constraint: the existing flat model keeps working and keeps producing the same output.** Every refactor task must pass the regression snapshot (T1).

## Design decisions

- **Fourier/FFT, not Chebyshev.** No hard boundaries: longitude is periodic, and the poles are handled by the harmonic basis.
- **Spherical harmonics, not 3D Cartesian.** Y_l^m = P_l^m(sin φ) e^{imλ}. Laplacian is diagonal: -l(l+1)/a². Gaussian latitude grid, triangular truncation, nlat ≈ (3T+1)/2 for dealiasing.
- **Vorticity-divergence form.** Prognostic ζ, δ, h as spectral coefficients; (u,v) recovered from ψ, χ. Nonlinear terms evaluated on the grid (transform method). Semi-implicit for gravity waves.
- **Geometry plug-in interface** (`src/geometries/<id>.js`):
  ```
  { id, nx, ny, wrapY, metricBuf, createState(), schemes, renderConfig, destroy() }
  ```
  `metricBuf` is a per-row buffer (dx_eff(j), dy_eff(j), cosφ(j), f(j)). Flat geometry = all 1s, so flat output must be unchanged.
- **Schemes are registered per geometry.** LF and RK4 -> `flat` only. Spectral -> `sphere` only. Spectral writes grid-space h,u,v into the shared `[h1|u1|v1|h2|u2|v2]` layout so render and tracer keep working.
- **Switching:** scheme and layer switches preserve state; a geometry switch resets state (grid shapes differ). Buffers are allocated per geometry (no module-level GRID_NX/NY).
- **Params struct** is currently hand-duplicated per shader (and slot 16 `q_sat` is outside the tracer's struct). Consolidate into one shared WGSL snippet / one JS layout definition.

## Tasks

Dependencies: T1 -> T2 -> T3 -> T7. T4, T5 are independent (new files only) and can run in parallel with T1-T3. T6 needs T4+T5+T3. T8 needs T3 (flat) and T7 (sphere).

- [ ] **T1 — Regression snapshot.** Read all source. Add a way to run the flat model headlessly/deterministically for N steps from the fixed IC in each scheme (LF, RK4; 1-layer and 2-layer) and record checksums plus sample values to `tests/flat-snapshot.json`, with a script/page to re-check. Deliverable: snapshot + one-command check + notes on how it was verified.
- [ ] **T2 — Refactor to a geometry interface, flat only.** Extract grid constants from `sim.js`, introduce `src/geometries/flat.js` per the interface above, make the tracer and render read from it, split `sim.js` into SWE state / tracer state / params, and consolidate the params struct. No behaviour change; T1 snapshot must pass bit-for-bit (or document and justify any difference).
- [ ] **T3 — Geometry selector in UI.** Geometry dropdown in `index.html`/`main.js`; disable inapplicable controls; geometry switch = reset. Only `flat` is available until T7.
- [ ] **T4 — WebGPU FFT module.** `src/spectral/fft.js` + WGSL. Batched real-to-complex / complex-to-real 1D FFT along the longitude axis, power-of-two sizes (≥ 64, up to 512), plus a plain-JS CPU reference and tests. Deliverable: round-trip error and comparison vs naive DFT.
- [ ] **T5 — Legendre transform module.** `src/spectral/legendre.js`: Gauss-Legendre nodes/weights, normalized associated Legendre P_l^m and derivative-weighted H_l^m tables for triangular truncation T, forward (grid->spectral) and inverse as batched matmul in WGSL, plus CPU reference and tests. Deliverable: round-trip grid->spectral->grid error for random band-limited fields, and exact Laplacian eigenvalue check.
- [ ] **T6 — Spherical harmonic transform (SHT).** Compose T4+T5 into `src/spectral/sht.js`: `analysis(grid) -> coeffs`, `synthesis(coeffs) -> grid`, plus vector synthesis (ζ,δ -> u,v via ψ,χ). Validate on analytic fields (e.g. Y_2^1, solid-body rotation).
- [x] **T7 — Sphere geometry + spectral SWE scheme.** Split into T7a (CPU float64 reference solver, Williamson 2 and 5), T7b (GPU kernels and RK4 scheme), T7c (sphere geometry, render, UI). Full spec: `docs/SPEC-T7-sphere-swe.md`.
- [ ] **T8 — Tracers (both geometries) + latent-heating feedback.** Split into T8a advection, T8b physics + precip field, T8c display/UI, T8d feedback. Spec: `docs/SPEC-T8-tracers.md`.
- [ ] **T9 — Docs.** Update README: roadmap (replace the Stage 8 "sphere projection" wording), architecture, controls, geometry recipes.
- [x] **T10 — 3D globe rendering (sphere geometry).** Custom WGSL ray-cast globe, no third-party library: fullscreen pass, ray-sphere intersection per pixel, hit point -> (lon, lat), bilinear sampling of the existing simulation storage buffers (h, zeta, tracer, precip) on the Gaussian grid (fixes the blocky nearest-cell look; handle pole rows and longitude wrap; non-uniform Gaussian latitude spacing for the lookup). Camera uniform (rotation as a quaternion or lon/lat/tilt + zoom), drag-to-rotate and wheel/pinch zoom with touch support, optional slow auto-rotate, simple limb darkening / atmosphere rim and a graticule. A "view" control (map / globe) on the sphere geometry reusing the same display modes and gains. Flat geometry untouched. Must stay phone-cheap (one fullscreen pass, no extra buffers beyond a camera uniform). Run after T8c so display modes are final and `render-sphere.wgsl` isn't being edited concurrently. Verify with screenshots from several camera angles including both poles (no pole artifacts), the date line seam, and zoom extremes. DONE (uncommitted at time of writing): `src/shaders/{sphere-display,render-globe}.wgsl`, `src/camera.js`, `src/camera-controls.js`, view control in `main.js`; tests `tests/camera.test.mjs`, `tests/globe-gpu.html`.
- [ ] **T11 — GFD demo presets / initial conditions.** Sphere ICs + presets: (a) retrograde Rossby-Haurwitz wave R=4 on a resting sphere (expect ~24 deg/day westward drift, a full lap in ~15 days; verify against the analytic phase speed -2*Omega/((R+1)(R+2))); (b) equatorial bump -> eastward Kelvin wave at sqrt(g*H) plus westward Rossby/Yanai waves (include a shallow-depth variant, e.g. 500 m, that is slow enough to watch; verify the Kelvin speed); (c) geostrophic adjustment pair (small vs large bump relative to L_R = c/f, Omega slider demonstrates the scale selection); (d) Galewsky et al. 2004 barotropic-instability jet (80 m/s at 45N, balanced height field, small perturbation; vortex roll-up in ~4-6 days); (e) optional: a symmetric two-hemisphere jet variant. Flat presets: equatorial Kelvin/Rossby-gravity demo (f0=0, small beta, RK4; untested assumption that it works well — verify, note the periodic-y f_eff discontinuity and LF instability at large beta), geostrophic adjustment, linear Rossby waves. Each preset documents what to look for and which display to use. Also correct the README's overstated flat claims (the flat model is linearized: no advection, so no instabilities or eddies).
- [ ] **T12 — Moisture toggle / basic SWE mode.** A moisture on/off switch (both geometries) that skips tracer, mass-fixer and latent-heating passes, hides moisture/precip/lambda controls and display modes (falling back to a height or vorticity view if one is active), with state preserved when toggled back on (or reset, decide and document). Flat: combined with the existing 1-slab toggle this gives a basic single-layer SWE toy. Check that disabling moisture costs no GPU work and leaves SWE output bit-exact versus the lambda=0 path.
- [ ] **T13 (optional) — Sphere forcing for sustained jets.** Newtonian relaxation of Phi' toward a latitude-dependent equilibrium plus linear drag (and/or weak stochastic stirring) in the spectral scheme, so zonal jets and eddies can be maintained on the sphere. Needs a spec; not started.

## Execution notes

- Agents must not start another dev server (one is already running on :5173) and must not commit; the lead reviews and commits.
- WebGPU may not be testable headlessly. Every task must state exactly what was and was not verified, and prefer CPU-reference tests runnable under plain `node` where possible.

## Known limitations / backlog

- Tracer physics and advection accuracy improvements are deferred: see "Deferred" in `docs/SPEC-T8-tracers.md`.
- [ ] **T14 — Investigate flat default grid-scale growth.** T8d's agent observed (pre-existing, identical on committed code) that the default flat setup (Lax-Friedrichs, two layers, lambda = 0, moisture on) grows a grid-scale h1 mode from about step 14000, reaching +/-143 by step 20000 while max|u| stays ~0.11. Find the cause (LF checkerboard/odd-even decoupling? relaxation term? two-layer coupling?) and fix or document; must keep the flat snapshot unchanged unless the fix is intentional (then re-baseline with a justified diff).
