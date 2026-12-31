# WebGPU Shallow Water

A browser-based interactive shallow-water simulator that runs entirely on the GPU (WebGPU compute shaders). No server, no runtime dependencies beyond Vite for development.

It has two switchable geometries:

- **sphere** (the default): the nonlinear single-layer shallow water equations on a rotating sphere, solved with a spherical-harmonic spectral transform method, shown on a 3D globe or an equirectangular map.
- **flat**: a doubly-periodic flat torus with a **linearized** one- or two-layer model, Lax-Friedrichs or RK4, thermal relaxation and a beta-plane.

A passive moisture tracer with evaporation, precipitation and an optional latent-heating feedback runs on both geometries.

**Live demo:** https://goatsthatcode.github.io/webgpu-shallow-water-sim/

**Requires:** a browser with WebGPU: Chrome 113+ or Safari 18+. (Safari/iOS is untested, see [Known limitations](#known-limitations--backlog).)

```bash
npm install
npm run dev      # then open the URL Vite prints (path: /webgpu-shallow-water-sim/)
npm run build    # production build into dist/
```

The page opens on the **sphere** geometry, **globe** view, the **bump** test case (a height bump at 30N on a resting rotating sphere), with **moisture on**.

Features:

- Spherical SWE: spectral solver at a selectable resolution (T42 64 x 128 default, T63 96 x 256, T85 128 x 256), RK4, SI units; Williamson test cases 2 and 5 plus Rossby-Haurwitz, equatorial Kelvin, geostrophic-adjustment and Galewsky-jet setups.
- Ray-cast 3D globe (drag, zoom, auto-rotate) and an equirectangular map, both with bilinear sampling option.
- Flat torus: LF and RK4 schemes, 1-slab or 2-slab, f-plane/beta-plane, thermal relaxation, hyperdiffusion.
- Moisture tracer with semi-Lagrangian advection, q_sat(T), evaporation, precipitation, accumulated precipitation display and latent-heating feedback.
- Scenario menus (a scenario = initial condition + sliders + display + view + moisture + forcing in one choice) with a one-line "what to look for" description per scenario, for both geometries. Click-to-perturb on the sphere (see below).
- A moisture on/off switch; with it off the tracer does no GPU work at all (plain shallow water).

---

## Geometries and the equations

### Flat torus (linearized)

The flat model is the **linearized** shallow water system on a doubly-periodic 256 x 256 domain (a mathematical torus). There are **no advection terms** (no `u·∇u`, no `u·∇h`) and the model is never nonlinear. One layer is:

```
∂h/∂t = −H(∂u/∂x + ∂v/∂y)  −  (h − h_eq)/τ  −  ν₄∇⁴h
∂u/∂t = −g∂h/∂x  +  f_eff·v  −  ν₄∇⁴u
∂v/∂t = −g∂h/∂y  −  f_eff·u  −  ν₄∇⁴v
```

where:
- `h(x,y,t)` — height perturbation around mean depth H
- `u, v` — horizontal velocity components
- `g = 1` — non-dimensionalized gravity
- `f_eff(j) = f₀ + β·(j − ny/2)` — effective Coriolis parameter (beta-plane); j is the row index
- `h_eq(j) = −A_eq·cos(2π·j/ny)` — thermal equilibrium profile (warm centre row j = ny/2, cold edges j = 0, ny); Newtonian relaxation acts on the upper layer only
- `ν₄` — hyperdiffusion coefficient (RK4 only)

The default is the **two-slab** version: a second layer (depth `H₂`, interface height `h₂`) is added, the upper-layer momentum feels the free-surface gradient `∂(h₁+h₂)/∂x`, and the lower layer additionally feels the reduced-gravity term `g′∂h₂/∂x`, with `g′ = g(ρ₂−ρ₁)/ρ₂` (slider). The upper-layer thermal relaxation and the tracer advection use layer 1. The "1-slab" button switches to the single-layer system above (layer 2 is zeroed). See `src/shaders/rhs.wgsl` for the exact two-layer tendencies. Two-layer physics exists only in the flat geometry and is also linearized.

The **gravity wave speed** is `c = √(gH)` (`√(H₁+H₂)` barotropic for two slabs). The **Rossby deformation radius** is `L_R = c/f`.

**What the linearized flat model can show:** linear gravity waves, geostrophic adjustment (a balanced vortex left behind a radiating ring), the thermal-wind response to the relaxation profile (a zonal flow in balance with the meridional `h` gradient), linear Rossby waves (needs β), equatorial Kelvin waves on a beta-plane, and two-layer internal/barotropic modes.

**What it cannot show:** wave steepening or shocks, barotropic/baroclinic instability, eddy growth, storm tracks, or any flow that stirs itself. Every tendency is linear in the perturbation, so waves superpose and never interact, and no jet ever becomes unstable. The two-layer option is therefore not a route to baroclinic instability or storm tracks. For instabilities and nonlinear eddies use the sphere geometry (Galewsky jet, Rossby-Haurwitz wave), which is nonlinear. A moisture tracer *is* advected by the flat flow, but only transient linear flow stirs it.

### Sphere (nonlinear, spectral)

The sphere solves the **nonlinear single-layer shallow water equations** in **vorticity-divergence form**, in SI units (a = 6.37122e6 m, Ω = 7.292e-5 s⁻¹, g = 9.80616 m s⁻²). With `μ = sin φ`, `Φ = g·h*` the geopotential of the fluid depth (`h* = h − h_s`, h_s = surface topography), `Φ = Φ̄ + Φ′` (Φ̄ constant = area mean), `η = ζ + f`, `KE = (u²+v²)/2`, and `V = (u, v)`:

```
∂ζ/∂t  = −∇·(η V)
∂δ/∂t  = +k·∇×(η V)  −  ∇²(Φ′ + Φ_s + KE)        Φ_s = g·h_s
∂Φ′/∂t = −Φ̄·δ  −  ∇·(Φ′ V)
```

`(u, v)` are recovered from the streamfunction and velocity potential, `ζ = ∇²ψ`, `δ = ∇²χ`. The prognostic fields are spectral coefficients of ζ, δ and Φ′; h and (u, v) are written back to the grid after every step for rendering and the tracer. Keeping the perturbation Φ′ avoids f32 cancellation on the GPU.

**Method: the spectral transform method.** Fields are expanded in spherical harmonics `Y_l^m = P_l^m(sin φ) e^{imλ}` with triangular truncation at **T42** by default (**T63** and **T85** selectable, see "Sphere resolution" below). The transform is a longitude FFT (WGSL, power-of-two length) followed by a Gauss-Legendre transform in latitude (batched matrix products in WGSL) on a **64 x 128 Gaussian grid** at T42 (64 latitudes, 128 longitudes; the resolution table `RESOLUTIONS` is at the top of `src/geometries/sphere.js`). Nonlinear products are formed on the grid and transformed back. Why this way: the Laplacian is diagonal in harmonic space (`−l(l+1)/a²`), so ψ, χ and the `∇²` in the divergence equation are exact and cheap; there is no pole singularity and no polar filter; and the Gaussian grid with `nlon ≥ 3T+1`, `nlat ≥ (3T+1)/2` (T42: 128 ≥ 127, 64 ≥ 63.5) removes aliasing of the quadratic products.

**Time stepping:** classical explicit **RK4**, `dt = 600 s` at T42 (400 s at T63, 300 s at T85; the measured stability limit of the hardest case, the Galewsky jet, is about 1225 / 812 / 587 s, so every resolution keeps a ~2x margin and needs no Robert-Asselin filter). One step is 20 compute dispatches in a single compute pass (one extra dispatch writes the grid output). The RK4 stage combination is fused into the tendency kernel.

**Dissipation:** a per-step spectral integrating-factor filter (a ∇⁸-type hyperdiffusion), applied to ζ, δ and Φ′ once after each full RK4 step (operator split, not inside the stages):

```
c_lm  *=  exp( −dt · K · ( l(l+1) / (T(T+1)) )^p ),     K = 1/(3 h),  p = 4
```

With dt = 600 s the per-step factor is 0.946 at l = T and `1 − 8.4e-14` at l = 1; l = 0 is untouched. K was chosen a priori as roughly the advective time across one T42 grid interval, not tuned. K is a rate per unit time at the truncation wavenumber, so the highest resolved wavenumber e-folds in 3 h at every resolution and every dt (per-step factors 0.946 / 0.964 / 0.973 at T42 / T63 / T85); a fixed physical scale is damped much less at higher T. The ν₄ slider is hidden on the sphere (the filter is not user-adjustable).

**Accuracy (Williamson et al. 1992 test cases)**, measured by `node tests/swe-sphere.test.mjs` (float64 CPU reference, T42, dt = 600 s; re-run for this README, all checks pass, about 50 s):

| Test | Result |
|---|---|
| Case 2 (steady zonal flow), 5 days, alpha = 0 and pi/4, filter on | normalized l1 / l2 / linf of h = 7.5e-10 / 8.8e-10 / 1.9e-9 (error is entirely the filter acting on the l = 2 part of h); filter off: l2 = 1.4e-15 (alpha 0), 2.7e-15 (alpha pi/4) |
| Case 5 (flow over a mountain), 15 days | stable; mass drift 0 in the (0,0) coefficient and 7.6e-15 by grid quadrature; energy drift −1.25e-6, potential enstrophy drift −9.85e-5; day-15 h in [5032.63, 5953.68] m; a saved day-15 snapshot is `tests/swe-sphere-ws5-day15.json` |
| Linear gravity waves | measured phase per step equals the RK4 prediction to ≤ 1e-13 (l,m up to (42,42)) |

GPU (float32) versus the float64 CPU solver, from `tests/swe-sphere-gpu.html` as documented in `docs/SPEC-T7-sphere-swe.md`: case 2 after 5 days l2(h) = 1.2e-7 (alpha 0) and 2.6e-7 (alpha pi/4); case 5 day-15 snapshot samples differ from the CPU by at most 0.0095 m; one filtered RK4 step differs by about 1e-6 of the field maximum. The f32 limit dominates those numbers.

Test cases in the UI (`src/geometries/sphere-ic.js`): `WS2: steady zonal flow`, `WS2: steady flow, tilted 45°` (uses the rotated Coriolis parameter, so the flow stays steady), `WS5: flow over a mountain`, `height bump, resting sphere` (default), `Rossby-Haurwitz wave R=4`, `equatorial bump (Kelvin wave)`, `Galewsky jet (barotropic instability)`, `Galewsky jets, both hemispheres`, `rest (uniform depth; for radiative forcing)` (a motionless layer of uniform depth, 5000 m by default, set by the mean-depth slider, no terrain: the starting point for the forcing below) and `manual (click to perturb)` (the same resting layer; you add the bumps by clicking, see below). They are chosen in the collapsed `advanced: initial conditions` group (`initial condition` menu), or set by a scenario. The balanced cases (R-H, Galewsky) get their height from nonlinear balance computed on the CPU at the page's truncation.

### Radiative forcing and drag (sphere; T13)

An optional **forcing** switch (off by default; then nothing is computed and every other result is bit-identical) adds two terms to the spectral model, applied as an exact operator split once per step after the RK4 update and the filter (`docs/SPEC-T13-forcing.md`, `src/spectral/forcing.js`, `src/spectral/swe-forcing.wgsl`):

```
∂Φ′/∂t  += −(Φ′ − Φ_eq′) / τ_rad          Newtonian relaxation toward an insolation-driven equilibrium
∂ζ/∂t, ∂δ/∂t  += −(ζ, δ) / τ_drag          Rayleigh drag (surface friction)
```

`Φ_eq′ = g·ΔH·Q̂(φ, λ)` where Q̂ is the insolation with its area mean removed (so the mean depth never changes) and scaled so that **ΔH is the equilibrium height contrast at equinox** (equator minus pole for the zonal mean, sub-solar point minus night side for the point sun). Two sun modes: `zonal mean` (day-averaged insolation of a spinning planet for the declination set by the season slider; symmetric in longitude, gives Earth-like jets) and `point sun` (a fixed sun at a chosen longitude, `max(0, cos zenith)`: a frozen day side and night side, a tidally locked planet). In a single layer the "temperature" is the height field: warm = deep.

What to expect (measured, depth 5000 m, ΔH 3000 m, τ_rad 10 d, τ_drag 20 d, the defaults): from rest at equinox a westerly jet forms in each hemisphere near 60 degrees, 15.6 m/s at day 10, 25.7 at day 30, 28 m/s steady from day 90 (jet speed is about 9.3 m/s per 1000 m of ΔH). The jets are in gradient-wind balance to 0.05%. At the solstice (declination 23.4 degrees) the winter hemisphere gets **one** strong jet (about 52 m/s near 40 degrees after 60 days) and the summer hemisphere only weak easterlies. ΔH is limited to **0.6 × the mean depth** (the cold pole must keep a positive depth). **Limitations:** this is one layer, so "temperature" is the height field and there is no vertical structure or moist convection; the forced jets are broad and **stable, with no eddies** at the defaults (the Rayleigh-Kuo criterion is not met and drag damps any perturbation, so no weather appears); the **point sun is a prescribed, frozen day side** unless the diurnal cycle below is switched on (and even then the sun only circles the planet: no seasonal cycle, the declination stays at the slider value); the day-night height contrast is strongly flattened by gravity waves unless the layer is shallow and τ_rad short (the `tidally locked` preset uses 1000 m, τ_rad 1 d).

**Diurnal cycle (T13b, point-sun mode only).** The `diurnal cycle (moving sun)` checkbox (shown in Row 7 while forcing is on and the sun is `point sun`) makes the sub-solar point circle the planet **westward** (like the real sun), once per `day length` hours (3-240 h, default 24; the solar day, i.e. relative to the surface), starting from the `sun lon` slider at t = 0. The season (declination) stays static. Zonal-mean mode is already the day average, so the switch is hidden there. `Φ_eq′` is built once for a sun at longitude 0 and rotated on the GPU every step, `c_l^m → c_l^m e^{−i m lon_s(t)}` (exact, no new transform); `lon_s(t)` is evaluated in float64 from the absolute model time of the step midpoint, never accumulated, so it is independent of dt (600/400/300 s at T42/T63/T85), of the speed slider and of resolution switches, and a reset puts the sun back at `sun lon`. Changing `day length` mid-run keeps the sun where it is (no jump); moving the `sun lon` slider mid-run puts the sun there. A small yellow dot marks the sub-solar point on the map and globe while the point sun is on (also for a static sun); the readout `sun at …°E` next to the day-length slider follows it. Off (the default) = the unchanged static forcing kernel, bit-identical.

What to expect (measured, depth 1000 m, ΔH 600 m, τ_drag 5 d): the warm patch tracks the sun, but **how much it swings is set by τ_rad against the day**. When the relaxation is the limit the equator swings by about (ΔH/2)/√(1+(2π τ_rad/day)²) (ΔH/2 = 300 m here): 16% at τ_rad = 1 day and a 24 h day (measured ±45 m on the equator, ~190 m peak to peak over the globe), only 1.6% at the default τ_rad = 10 d (±8 m: invisible), and ±67 m at a 48 h day, ±115 m at 96 h; with a 10-day day (240 h) the layer has time to respond and gravity waves become the limit (±137 m, against ±254 m for pure relaxation). The pattern is not a simple blob: at 24 h it is a narrow equatorial tongue under the sun with a broader double lobe trailing to the east behind it; at 240 h a pair of warm lobes (Gill-like, one each side of the equator) sits under the sun with a long wind band trailing east. Runs are stable down to a 3 h day with τ_rad = τ_drag = 1 h (the exact-exponential split step cannot blow up, and the GPU matches the float64 CPU reference to 6e-8 there). There is no Nyquist-type limit on the sun's motion per step, because the rotation of the spectrum is exact for any angle; the only approximation is that the equilibrium is held fixed over a step at its midpoint value (second order in the angle moved per step): the sun moves 2.5 degrees per 600 s step on a 24 h day, 10 degrees per 300 s step at T85 with a 3 h day, and 20 degrees per 600 s step at T42 with a 3 h day (stable but coarse). Speed: the speed slider is "T42 steps per frame" at every resolution (600 s of model time per unit per frame), so a 24 h day takes 2.4 s at speed 1 and 60 fps (0.42 model days per second); at the preset default speed 4 a 24 h day would flash by in 0.6 s, which is why the `diurnal cycle` preset starts at speed 1. Moisture coupling works with the moving sun (the q_sat proxy follows the height field). Limitations: a single layer (no vertical structure, no ocean/land heat capacity: the response is the same over land and sea), a prescribed sun (no feedback of clouds or albedo), no seasonal cycle.

### Moisture tracer, precipitation and latent heating (both geometries)

A passive moisture field `q` is advected by the layer-1 (flat) / single-layer (sphere) velocity and exchanges moisture with a static saturation profile. Details live in `docs/SPEC-T8-tracers.md`. `q` starts at 0 (dry) on every reset.

- **Advection:** one scheme for both geometries, **semi-Lagrangian with quasi-monotone cubic interpolation**. Unconditionally stable (no CFL clamp); midpoint departure points; the sphere uses great-circle trajectories and pole continuation rows, so there is no polar singularity. The interpolated value is clamped to the min/max of the surrounding corner values, so there are no new extrema (no negative moisture, no ringing). It runs once per SWE step on both geometries.
- **Saturation:** `q_sat = q_sat0 · exp(γ·T)` with γ = 1 and a **static** temperature proxy: `T = −cos(2π j/ny)` on the flat grid and `T = cos(2φ)` on the sphere (the same shape). So q_sat is 7.4 times larger at the equator than at the poles; the `q_sat` slider scales `q_sat0`.
- **Evaporation (bulk):** `E = k_evap · max(0, q_sat − q)`.
- **Precipitation:** `P = k_prec · max(0, q − RH_crit·q_sat)`, `RH_crit = 0.9`. Both are applied in a limited form (`k·dt` capped at 1), so q never overshoots q_sat or drops below `RH_crit·q_sat`. Poleward-moving moist air rains out because q_sat falls.
- **Rate units:** the `k_evap`, `k_prec` sliders are per model time unit on the flat grid and **per model hour** on the sphere.
- **Moisture coupling to the forced temperature (sphere, forcing on, T13c):** the `couple moisture to temperature` checkbox replaces the static profile by an evolving per-cell proxy from the height field, `T = 0.6 + (h − h̄)/(0.4·ΔH)` clamped to ±1.5 (h̄ = area-mean depth), so q_sat, evaporation and rain follow the forced warm belt (and move with the season slider). The constants were chosen so that at equinox the equator-pole range of T is about 2 like the static profile (1.75 for the spun-up default state, 2.4 for the equilibrium field) and the equator is near +1: see `K_COUPLE` / `T_OFFSET` in `src/tracer-physics.js`. It is one-way (the moisture does not change the dynamics beyond the optional λ term), off by default, and only shown while forcing and moisture are on; with it off the old static path runs unchanged (separate lazily built kernel `cs_apply_coupled`). Because the tropical height field is flat (the tropics are nearly isothermal in this layer), the coupled q_sat has a broad tropical plateau rather than the static profile's equatorial peak.
- **Display:** `tracer q (moisture)`, `precipitation rate` (this step's P) and `accumulated precipitation` (running sum since reset, display only).
- **Global mass fixer:** after advection q is rescaled multiplicatively (area-weighted) so advection does not change total moisture. On by default (`sim.setMassFixer`, no UI control).
- **Latent heating feedback λ:** where it rains, the layer gains depth: flat `dh₁/dt += λ·(P − mean P)` (λ in h₁ units per unit q; slider 0 to 0.1, step 0.005), sphere `dΦ′/dt += g·λ·(P − mean P)` (λ in metres per unit q; slider 0 to 1500, step 50). The global mean of P is subtracted so mean depth does not drift (it stands in for radiative cooling; on the sphere the (0,0) coefficient is simply dropped, so Φ′₀₀ stays exactly 0). The default is **0 (off)**, and λ = 0 leaves the SWE fields bit-identical. The slider maxima are half of the largest value that stayed well-behaved in long test runs; λ is reset to 0 when switching geometry because the units differ.
- **Moisture switch:** the `moisture` checkbox (on by default, kept across geometry switches). Off: no tracer, mass-fixer or mean-P pass is encoded, latent heating is inactive regardless of the λ slider (the SWE then matches moisture-on with λ = 0 bit for bit), the moisture sliders and display modes 6-8 are hidden (a moisture display falls back to the default SWE view). Turning it on again starts from dry air.

**Known limitations of the tracer (honest list):**

- **Sphere advection accuracy is modest.** Williamson case 1 (a cosine bell once around the sphere, T42, dt 600 s) gives normalized l2 of about 0.26-0.30 (0.29-0.31 with the mass fixer; alpha = 0, pi/4, pi/2 give 0.297 / 0.258 / 0.294 without it), and peaks are cut to roughly 62-71% of the initial max. The cause is repeated re-interpolation every step at a small Courant number (about 0.07) plus the quasi-monotone limiter clipping peaks; without the clamp l2 would be about 0.21. This was accepted on purpose (decision log in the T8 spec); flat translation is much better than the old upwind scheme (peak 0.86 versus 0.11).
- **The mass fixer is a global correction, not a conservative scheme:** without it the sphere W1 mass drifts by +1.5% to +6.7% per revolution; with it, by about 1e-5 or less (in those tests it only scales q down, and it does not improve the l2 error).
- **q_sat is static by default** (a fixed function of latitude/row). On the sphere with forcing on, the optional coupling switch above makes it follow the height field; the feedback of moisture on the temperature is still only the optional λ term.
- **The feedback is lagged by one tracer step** (the P used in the SWE tendency is from the previous tracer step).
- **No damping balances the feedback on the sphere.** There is no radiative or frictional sink, so at large λ the moist feedback runs away: for Williamson 5 (k_evap 0.01) 4000 m gave NaN by day 30 and 3000 m survived 30 days with the layer nearly emptied; above about 1000 m the feedback still grows after day 30. Watch long runs at high λ. On the flat grid a moist runaway grows above λ ≈ 0.2 (the linear model never produces NaN, but amplitudes keep rising).
- Evaporation is uniform (no land/ocean mask, no wind dependence); there is no re-evaporation of rain, no vertical structure for moisture. See the backlog below.

---

## Grid and numerics

### Flat grid

| Property | Value |
|---|---|
| Grid | 256 × 256, doubly-periodic |
| Grid spacing | dx = dy = 1 (non-dimensional) |
| Time step | dt = 0.4 |
| State layout | `[h1 \| u1 \| v1 \| h2 \| u2 \| v2]` packed in one GPU storage buffer, 6 · 65536 f32 |
| Ping-pong | Two state buffers; the scheme alternates read/write each step |

### Flat numerical schemes

**Lax-Friedrichs (1st order)**

Replaces the cell-centre value with its spatial average before subtracting the flux divergence:

```
h_new = ¼(h_r + h_l + h_u + h_d) − (dt/2dx)·H·(u_r − u_l + v_u − v_d)
```

The averaging is equivalent to baking in numerical diffusion of `dx²/(4dt)·∇²` at every step. This keeps the scheme stable for the purely imaginary eigenvalues of the SWE (unlike RK2/forward Euler, which are only stable on the real axis). The tradeoff is that LF diffusion dominates over any physical diffusion at short wavelengths and smears sharp features.

Because LF sits exactly at `|G(k=π)| = 1` at the Nyquist frequency, adding any explicit hyperdiffusion (ν₄) would push `|G| > 1` and immediately blow up. ν₄ is silently ignored in LF mode.

For the same reason the Newtonian relaxation is applied to the LF-averaged `h₁` rather than the centre value (fix T14): the averaging maps the `(π,π)` checkerboard to `−1×` itself and the centred differences cannot see it, so a damping term on the centre value gives `G = −(1 + dt/τ)` and the checkerboard grew ×3.8 per 1000 steps at the default τ = 300 (visible from about step 14000). On the averaged value `G = a·(1 − dt/τ)` with `|a| ≤ 1`, which damps it.

**LF is unstable for large `f_eff·dt`.** Coriolis is still forward Euler on centre values, which amplifies by `√(1 + (f·dt)²)` per step. So LF is only usable for small `f_eff·dt`: runs with f ≥ 0.08, or with β ≥ 0.01 (the beta-plane `f_eff` reaches 1.3 at the domain edge), grow without bound in LF. **Use RK4 for recipes 3 and 4 below** and for any run with large f or β.

Stability limit (LF): `c·dt·(1/dx + 1/dy) ≤ 1`, i.e. `c ≤ 1.25`. For one layer c = √H; for two slabs the barotropic speed `√(H₁+H₂)` counts, so H₁ + H₂ ≤ 1.56. The sliders go to 1.0 each, so a two-slab run with both depths near 1 (c = 1.41) is outside the LF limit (use RK4 there); the defaults (0.25 + 0.25, c = 0.71) are fine.

**RK4 (4th order)**

Classical 4-stage Runge-Kutta applied to the centered-difference SWE tendency. No spatial averaging, so no built-in numerical diffusion. RK4's stability region covers the imaginary axis up to `|λ·dt| ≤ 2√2 ≈ 2.83`. For the centred-difference operator the largest wave frequency is `ω = c√2` (each direction contributes at most `c·|sin k|/dx`), so `c·dt ≤ 2`, comfortably satisfied for c ≤ 1.41 and dt = 0.4. The hyperdiffusion eigenvalue is `64·ν₄` for the 13-point stencil, and RK4's real-axis limit is about 2.78, so `ν₄·dt·64 ≲ 2.78` gives ν₄ ≲ 0.108; the slider maximum of 0.10 sits just inside this (derived, not separately tested).

Each step uses 8 compute passes (k1 → stage → k2 → stage → k3 → stage → k4 → finalize), five pipelines and three temporary GPU buffers (k, stage, accumulator). Use RK4 for any run where small-scale structure matters: Rossby waves, geostrophic vortices, Kelvin waves.

**Why not RK2 (Heun's)?** Heun's stability region covers only the real axis. SWE eigenvalues are purely imaginary `±ic|k|`, so RK2 is unstable for the SWE regardless of time step size.

**Why not implicit schemes?** Fully implicit methods need a large sparse linear solve each step, awkward on a GPU. IMEX splitting is feasible but adds complexity. For the linearized problem with a controllable wave speed, explicit RK4 is stable and efficient.

### Sphere grid

| Property | Value |
|---|---|
| Truncation / grid | T42, 64 Gaussian latitudes × 128 longitudes (8192 cells; the flat grid has 65536) by default; T63 / T85 selectable (table below) |
| Time step | dt = 600 s of model time at T42 (shown as days in the status line) |
| Scheme | `spectral-swe`: RK4 + per-step spectral filter (the only sphere scheme; the scheme menu is hidden) |
| State layout | one buffer, 6 blocks of nlat·nlon f32: `[h \| u \| v \| ζ \| h_s \| f]`, row-major `[j·nlon + i]`, j = 0 is the southernmost Gaussian row, longitude = 2π·i/nlon |
| Cost (Apple GPU) | about 0.13 ms per step at T42 (table below); phone speed is unmeasured |

### Sphere resolution

The `resolution` select (sphere only) switches the spectral truncation at run time. It restarts the run at t = 0 on the new grid but keeps everything else: test case, per-case depths, Ω, σ, display mode and gain, view, camera, smooth, terrain overlay, moisture switch and rates, λ, and the forcing settings (Φ_eq′ is rebuilt at the new T). Flat → sphere comes back at the last chosen resolution; the page starts at T42.

| Resolution | Grid (nlat × nlon) | dt | Measured largest stable dt (hardest case) | GPU ms/step, dry / moisture / forcing / moisture + forcing (Apple M-series, Chrome) | Model days per wall second at full load (dry) |
|---|---|---|---|---|---|
| T42 (default) | 64 × 128 | 600 s | 1225 s (Galewsky); 1350 s 10 km bump; 1500 s WS5 | 0.13 / 0.15 / 0.12 / 0.15 | ~50 |
| T63 | 96 × 256 | 400 s | 812 s (Galewsky); > 875 s bump; 1000 s WS5 | 0.23 / 0.31 / 0.23 / 0.32 | ~20 |
| T85 | 128 × 256 | 300 s | 587 s (Galewsky); > 600 s bump; 800 s WS5 | 0.35 / 0.46 / 0.37 / 0.50 | ~10 |

- `nlon` must be a power of two ≥ 3T+1 (the FFT), so T63 uses 256 longitudes (3·63+1 = 190); `nlat` is even and ≥ (3T+1)/2.
- dt follows the measured RK4 limits (WS5, Galewsky and its two-jet variant, Rossby-Haurwitz 4, Kelvin, a 10 km-deep bump and a forced solstice run with 52 m/s jets; details in `docs/SPEC-T7-sphere-swe.md`, "T18 results"), not a guess: the limit scales like 1/T and each dt keeps about 2x margin.
- Speed slider: on the sphere it counts T42 steps, i.e. each unit is 600 s of model time per frame at every resolution; T63 / T85 run 1.5x / 2x as many (shorter) steps per frame, and the label shows how many. Model time per real second therefore stays the same as long as the GPU keeps up; at speed 30 on T85 that is 60 steps (about 21-30 ms of GPU time) per frame.
- The status line shows the GPU time per step (timestamp queries; `≤` and a wall-clock upper bound where timestamps are unavailable).
- The per-step cost grows less than the T³ operation count at these sizes (2.7x from T42 to T85 here, because T42 does not fill this GPU); per model day T85 costs about 5.5x T42.
- Convergence (vs a T170 reference, 15 days of WS5): normalized l2 of h 1.6e-4 / 5.0e-5 / 2.6e-5 at T42 / T63 / T85; the Galewsky roll-up at day 6 is much sharper at T85 (vorticity l2 error 0.66 → 0.15).
- GPU memory: the largest single buffer is the Legendre table, 0.46 / 1.5 / 3.7 MiB (T42 / T63 / T85), about 2 / 6 / 9 MiB per geometry in total, far below the WebGPU default limits (128 MiB per binding, 256 MiB per buffer) that phones expose; workgroup counts and sizes are within the defaults too. An option the device cannot run would be shown disabled ("unavailable") with the reason as tooltip.
- Phones (extrapolated, **not measured**): assuming a phone GPU is 5-10x slower than this one, T85 would take about 2-4 ms per step, i.e. 16-30 ms of GPU time per frame at speed 4 (8 steps): usable but not smooth at 60 fps. T42 stays the default for that reason.

Block meaning: 0 = free-surface height h (m), 1 = u (m/s), 2 = v (m/s), 3 = relative vorticity ζ (1/s, diagnostic written by the scheme for the renderer), 4 = topography h_s (m), 5 = Coriolis parameter f on the full grid (1/s; a grid field because Williamson case 2 with a tilted axis needs a rotated f). Blocks 0-2 and 4-5 are the IC the geometry uploads; the scheme analyses it on reset and thereafter rewrites blocks 0-3 every step.

---

## Controls reference

Controls are hidden, not greyed out, when a geometry does not use them. The table columns "Flat" and "Sphere" give what applies. The Ω, initial condition, click-to-perturb, view and smooth/auto-rotate controls exist only on the sphere; the scheme menu, layer buttons, f, β, A_eq, τ, ν₄, H₂ and g′ exist only on the flat grid.

### Row 1 — Playback, geometry, scheme

| Control | Range / options | Default | Notes |
|---|---|---|---|
| pause / play | | playing | While paused, changing a control still redraws one frame |
| speed | 1–30 steps/frame | 2 | Simulation steps per rendered frame (flat: 0.4 each; sphere: T42 steps of 600 s, i.e. speed × 600 s of model time per frame at every resolution: T63 / T85 run 1.5x / 2x as many steps, shown next to the slider) |
| reset | | | Reloads the IC; σ, depth and initial-condition changes also reset |
| geometry | flat / sphere | sphere | Switching resets the state and keeps the shared sliders, except that gain takes the new geometry's default and λ is reset to 0 |
| resolution | T42 (64×128) / T63 (96×256) / T85 (128×256) | T42 | Sphere only. Restarts at t = 0 on the new grid and keeps every other setting (see "Sphere resolution") |
| initial condition | the 10 sphere cases above | height bump | Sphere only, inside the collapsed `advanced: initial conditions` group (a `<details>` under the scenario menu). Changes ONLY the starting state: resets the run, applies the case's default gain, keeps every other setting (a scenario, by contrast, sets the whole bundle). Changing it by hand marks the scenario menu `(custom)`; the click-to-perturb checkbox follows it (on for `manual`, off otherwise) |
| click to perturb | on/off | off (on for `manual`) | Sphere only. A click on the globe or map adds a Gaussian height bump to the running state; see "Click to perturb" |
| perturb amplitude | 10–500 m, step 10 | 100 | Shown while click-to-perturb is on. Height of the bump a click adds (shift-click: the same size, negative) |
| scenario | per-geometry list (see below) | first entry (`default`) | A whole bundle: initial condition, sliders, scheme, layers, display, view, camera, moisture and forcing; applying one resets the run and the description line shows what to look for. Shows `(custom)` once you change a setting by hand |
| scheme | Lax-Friedrichs / RK4 | Lax-Friedrichs | Flat only. State is preserved when switching |
| layers | 1-slab / 2-slab | 2-slab | Flat only. Switching resets |

### Row 2 — Physics

| Control | Range | Default | Notes |
|---|---|---|---|
| σ (IC width) | 0.03–0.20, step 0.01 | 0.10 | Flat: Gaussian IC width as a fraction of the domain (e-folding width σ·256 cells). Sphere: only for the `bump` case (e-folding radius 2σ radians, about 1270 km at 0.10). Takes effect on reset (changing the slider resets) |
| H₁ / H (depth) | flat: 0.02–1.0, step 0.01 | 0.25 | Flat. Wave speed `c = √H` (single slab) is displayed; for two slabs the barotropic speed `c_bt = √(H₁+H₂)` |
| H₂ (lower depth) | 0.02–1.0, step 0.01 | 0.25 | Flat, 2-slab only |
| mean depth | 500–10000 m, step 20 | 5960 (bump), 500 (Kelvin), 5000 (rest) | Sphere only (the same slider re-labelled), remembered per case, visible only for `bump`, `kelvin` and `rest`; changing it resets (and re-clamps the ΔH slider, see Row 6) |
| Ω (rotation, × Earth) | 0–3, step 0.05 | 1 | Sphere only. Rewrites the Coriolis grid live without resetting (watch the adjustment change) |
| f (Coriolis) | 0–0.20, step 0.005 | 0 | Flat. f-plane base Coriolis; display shows L_R = c/f |

### Row 3 — Display and view

| Control | Options / Range | Default | Notes |
|---|---|---|---|
| view | map / globe | globe | Sphere only. Same data, modes and gain; the simulation keeps running. The map is 2:1 equirectangular, the globe is 1:1 |
| display | see below | h anomaly | |
| gain | flat 1–40; sphere 1–200 | flat 5 (8 for the precipitation-rate display); sphere per case (bump 25, WS2/WS5 5, Kelvin 200 for h and 40 for vorticity, moisture modes 5) | Colormap amplification; resets to a readable default when the display mode or test case changes |
| palette | default (blue) / colour-blind safe (blue-orange) / viridis / rain (blues) / inferno / greyscale (print) | default | Flat and sphere (map and globe). Display only: the simulation is not touched, and the choice is kept across geometry, resolution and preset changes (a preset may set it with an optional `palette` id). Every palette covers every display mode: signed fields (anomalies, vorticity, zonal wind) use its diverging variant, non-negative ones (moisture, precipitation, wind speed) its sequential variant; `default` is the original map for all modes. Terrain contours and grid lines pick light or dark ink against the palette. See `docs/SPEC-T16-palettes.md` |
| smooth | on/off | map off, globe on | Sphere only. Bilinear interpolation between grid points (removes the blocky look) |
| terrain | on/off | on for WS5 and the `mountain` preset | Sphere, test cases with topography only (WS5; hidden otherwise). Overlay on map and globe: warm translucent tint, contour lines every 500 m and a white outline of the footprint (50 m) of the surface height h_s, with a one-line caption under the status text. Display only; does not change the simulation |
| auto-rotate | on/off | off | Globe only. Spins the globe at 8 degrees per second |

**Display modes** (flat, 1-slab shows modes 0-2 and 6-8; 2-slab adds 3-5; the sphere shows 0, 1, 2, 9, 10 and 6-8; modes 6-8 are hidden when moisture is off):

- **h anomaly** (0): flat `(h₁ − h_eq)·gain`; sphere `(h − area-mean initial depth)` scaled so that at gain 5 the colour range is ±700 m. Subtracts the background so only the dynamical deviation shows.
- **vorticity** (1): relative vorticity ζ. Flat uses centred differences in the fragment shader; sphere reads the ζ diagnostic block (gain 5 saturates at 3e-5 s⁻¹). Indigo is negative ζ, seafoam positive; for f > 0 a positive h bump is anticyclonic and shows indigo.
- **raw h** (2): `h·gain`, no reference subtracted.
- **wind speed |u|** (9, sphere): `√(u²+v²)` with 40 m/s mapped to full colour at gain 5 (so a 28 m/s jet is 0.7); gain scales it.
- **zonal wind u** (10, sphere): signed eastward wind, ±40 m/s at gain 5; westerlies seafoam, easterlies indigo.
- **h₂ interface** (3), **barotropic vorticity** (4), **baroclinic vorticity ζ₁−ζ₂** (5): flat two-slab only.
- **tracer q (moisture)** (6): dry = indigo, `q ≥ q_sat,eq` = seafoam at gain 5.
- **precipitation rate** (7), **accumulated precipitation** (8): dry = ocean blue, bright where it rains.

The colormap is shared by all modes: negative → deep indigo, zero → ocean blue, positive → bright seafoam.

### Globe camera (sphere, globe view)

| Input | Action |
|---|---|
| drag | rotate (the surface follows the pointer; releases with a little inertia) |
| wheel / two-finger pinch | zoom (camera distance 1.25–8 sphere radii, default 3.2) |
| shift + horizontal drag | tilt (roll) |
| double-click / double-tap | reset the camera (also clears the tilt) |
| auto-rotate checkbox | slow spin |

Touch is supported. A 30-degree graticule is drawn, fainter when zoomed out. Applying a sphere scenario also sets the camera (and turns auto-rotate off).

### Row 4 — Forcing / dissipation (flat only)

| Control | Range | Default | Notes |
|---|---|---|---|
| ν₄ (hyperdiff) | 0–0.10, step 0.005 | 0.01 | ∇⁴ hyperdiffusion; **RK4 only** (ignored by LF). 13-point biharmonic stencil, k⁴ damping |
| A_eq (thermal) | 0–1.0, step 0.05 | 0.30 | Amplitude of the h_eq profile. 0 = no thermal forcing |
| τ (relax) | 20–2000, step 20 | 300 | Relaxation timescale (time units). Smaller = stronger nudging toward h_eq |
| β (beta) | 0–0.05, step 0.002 | 0 | Beta-plane parameter. Required for Rossby waves, and for the equatorial Kelvin wave's trapping |
| g′ (reduced g) | 0–0.5, step 0.01 | 0.02 | 2-slab only. Internal wave speed `c₂ = √(g′H₁H₂/(H₁+H₂))` is displayed |

### Row 5 — Moisture (both geometries; hidden when the switch is off)

| Control | Range | Default | Notes |
|---|---|---|---|
| moisture | checkbox | on | See "Moisture switch" above |
| k_evap (evaporation) | 0–0.05, step 0.001 | 0.01 | Per model time (flat) or per model hour (sphere); `E = k_evap(q_sat − q)` |
| q_sat (saturation) | 0.1–2.0, step 0.1 | 1.0 | Scales `q_sat0`; q_sat is about 7x larger at the equator than at the poles |
| k_prec (precipitation) | 0–5, step 0.1 | 2.0 | Rain-out rate above 0.9·q_sat |
| latent heating λ | flat 0–0.1 (step 0.005); sphere 0–1500 m (step 50) | 0 | Units shown in the label; live, no reset; off by default |

### Row 6 — Radiative forcing (sphere only; the controls appear when `forcing` is ticked)

| Control | Range | Default | Notes |
|---|---|---|---|
| forcing | checkbox | off | Switches the relaxation + drag on (live, no reset). Hidden on flat. Pair it with the `rest` test case (or a preset) to spin up from nothing |
| sun | zonal mean / point sun | zonal mean | See "Radiative forcing" above |
| season (declination) | −30…30°, step 0.5 | 0 | Latitude of the sub-solar point; 0 = equinox, +23.5 = northern summer. Rebuilds the equilibrium live |
| sun lon | 0–360°E, step 5 | 180 | Point sun only. With the diurnal cycle on it is the sun's longitude at t = 0 (and moving it mid-run puts the sun there at once) |
| ΔH (contrast) | 0 … 0.6 × mean depth, step 50 m | 3000 m | Equinox equator-pole equilibrium height contrast; about 9.3 m/s of jet per 1000 m. The slider maximum and the value follow the depth (a smaller depth clamps ΔH and moves the slider; the clamp is also applied by test-case changes and presets) |
| τ_rad | 0.25–60 days, step 0.25 | 10 | Relaxation time. Short = strong, fast response |
| τ_drag | 0.25–100 days, step 0.25 | 20 | Wind decay time. **The right end (100) means drag off** (shown as `off`) |
| couple moisture to temperature | checkbox | off | Only visible with forcing and moisture on; see the moisture section |

### Row 7 — Diurnal cycle (sphere, forcing on, point sun only)

| Control | Range | Default | Notes |
|---|---|---|---|
| diurnal cycle (moving sun) | checkbox | off | The sun circles the planet westward; hidden in zonal-mean mode and on flat |
| day length | 3–240 h, step 1 | 24 | Solar day (time for one lap relative to the surface). Shown only while the cycle is on, with a readout `sun at …°E` of the current sub-solar longitude. Changing it mid-run keeps the sun where it is. (The 10-day `slow day` preset needs the 240 h end.) |

Forcing settings persist across `reset`, scheme changes and geometry switches (a reset restarts the state; switching to flat and back keeps them; flat ignores and hides them).

---

## Click to perturb (sphere)

Tick `click to perturb` (it turns on by itself for the `manual (click to perturb)` initial condition, a resting rotating layer, and off for every other case) and click the globe or the map: a Gaussian height bump `amp * exp(-(d/r0)^2)`, `d` = great-circle distance to the clicked point, is added to the **running** state. The cursor becomes a crosshair while it is on.

- **Width:** the `σ` slider, with the same law as the `height bump` initial condition: `r0 = 2 σ` radians (σ 0.10 = 0.2 rad = 11.5 degrees of arc = 1270 km; the slider spans 0.03 to 0.20, i.e. 380 km to 2550 km). It takes effect at the next click. At T42 the narrowest widths (σ below about 0.05, under three grid cells) are smoothed by the truncation: a σ 0.03 bump differs from the ideal Gaussian by up to 15% of its amplitude.
- **Amplitude:** the `perturb amplitude` slider, 10 to 500 m (default 100). **Shift-click or alt-click** (a touch **long-press**, 0.45 to 3 s without moving) adds a depression of the same size instead.
- **Click vs drag:** a click is a press and release within 5 px and 300 ms. Anything that moves further is a drag (rotates the globe as before), a second finger is a pinch, a slow mouse press does nothing; the wheel and pinch zoom are unchanged. A **double-click on the globe** resets the camera as before and adds **one** bump (the second click of the pair is ignored, because the reset moves the surface under it); on the map both clicks add a bump.
- **Physics:** only the height is perturbed (no wind), so the bump is geostrophically unbalanced: a ring of gravity waves leaves at about sqrt(g H) (220 m/s at 5000 m, once round the planet in about two days) while a part of a large bump stays as a balanced vortex (the same adjustment as the `adjustment` scenarios). The area mean is removed (the layer elsewhere is lowered by about 1% of the amplitude at σ 0.10) so the total mass is unchanged. The tracer (moisture) is not touched.
- Works with moisture on or off, forcing on or off (also the moving sun), at T42 / T63 / T85, and while paused (the picture updates at once). A resolution switch or reset rebuilds the state from the initial condition; clicks after that apply to the new state. Details and checks: `docs/SPEC-T20-perturb.md`.
- **Limits:** clicks within about 3 degrees of the globe's limb, outside the disc or outside the canvas are ignored. On the other initial conditions the checkbox can be switched on by hand (the bump is then added on top of the running flow); it is off by default there so that dragging never surprises you. The map picks plain latitude (the map is linear in latitude) and the nearest-grid rendering means the bump's centre is only drawn to the nearest cell (2.8 degrees at T42).

## Scenarios (presets)

A scenario (the `scenario` menu; called a preset in the code and the tables below) is a whole bundle: initial condition, sliders, display, view, moisture and forcing. Each one sets sliders, scheme, layers, display and gain, and then resets the run; its description line (the "what to look for") appears under the controls. Changing any control a preset sets (a slider, select, checkbox or layer button) by hand, including the initial condition in the advanced group, switches the menu to a disabled `(custom)` entry and replaces the description with a neutral note; choosing a scenario again re-applies it. The theory numbers below are what the headless checks gate against; the checks are `tests/flat-demos.html` (flat, tolerances in the page) and `tests/sphere-demos.test.mjs` (sphere, float64 CPU solver, output quoted from a run for this README).

### Flat presets

| Preset | What to look for | Checked against |
|---|---|---|
| `default` | Page-start flat state: A_eq 0.3, τ 300, moisture on, LF, 2 slabs, no rotation. The bump radiates gravity waves while the warm band relaxes | (initial state) |
| `moisture demo (jets + eddies)` | Wide balanced bump (σ 0.2, H₁=H₂=0.08, f 0.03, β 0.002, τ 1500, k_evap 0.003, RK4): its rotating flow winds the central moisture band into filaments. λ is 0 | found by trial, no theory number |
| `basic SWE (1 layer, no moisture)` | Plain 1-layer RK4, f 0.02 (L_R about 25 cells), no moisture: gravity-wave rings and an adjusted core | (qualitative) |
| `gravity waves (no rotation)` | Ring expanding at `c = √H = 0.5`; try LF to see it smear | ring speed within 3% of `√H` and isotropic |
| `geostrophic adjustment` | f 0.05, H 0.25: a balanced vortex of radius `L_R = 10` cells stays behind. Wider bump keeps most of its height, narrow one radiates away | retained fraction vs the linear-PV balanced state `ĥ = ĥ₀/(1 + k²L_R²)`; small bump < 0.35, large > 0.8 retained |
| `equatorial Kelvin wave (beta-plane)` | f = βy vanishes on the middle row; an eastward Kelvin wave runs at `c = 0.5`, trapped within `√(c/β) = 11` cells, wrapping the x axis in about 1300 steps | eastward speed within 3% of `√H`, width within 10% of `√(c/β)`, `u = (g/c)h` within 5%, amplitude decay vs τ within 3% |
| `Rossby waves (mid-latitude beta-plane)` | f 0.15, β 0.002, H 0.5 (`L_R = 4.7`): the adjusted bump drifts west (about 30 cells by t = 800) | phase speed of modes m = 1-3 within 12% of `β/(k² + L_R⁻²)` |

### Sphere presets

| Preset | What to look for | Checked against |
|---|---|---|
| `default` | Page start: bump at 30N, 5960 m, moisture on, globe | (initial state) |
| `Rossby wave (Rossby-Haurwitz R=4)` | Four highs and lows drift **west**, about 22 degrees/day (a lap in about 16 days); the pattern is a wave, not advected by the wind | theory −24.07 deg/day (non-divergent, rigid lid); free-surface linear SWE −22.3, nonlinear model −22.4 (−6.9%) |
| `Kelvin wave (equator, 500 m)` | Opens in map view at gain 150. A 50 m equatorial bump (10% of the depth) splits: a ~20 m Kelvin crest runs east at about `√(gH) = 70 m/s` (+6%; one lap in about 6.3 days, wrapping the map edge), slower Rossby lobes go west. Switch to the globe for the face-on view | tracked speed 74.0 m/s = 1.057 × √(gH) (1.9% from sphericity, 3.8% finite amplitude); peak survives 1.5 laps, stable |
| `adjustment: small bump (radiates away)` | r₀ 640 km ≪ L_R 3300 km: collapses into gravity waves; about 1% stays | peak retained 0.9% at day 3 (f-plane theory 3.8%) |
| `adjustment: large bump (stays, geostrophic)` | r₀ 2550 km ≫ L_R 960 km (500 m): about 55% stays as a balanced anticyclone drifting west. Set Ω to 0 to see it radiate away | peak retained 56.7% (f-plane theory 70.1%); Ω = 0 keeps 2.2% |
| `jet instability (Galewsky)` | 80 m/s jet at 45N with a small perturbation: rolls up into vortices by day 4-6 (vorticity view). T42 resolves it coarsely | unperturbed jet height holds to 4.4 m over a day (filter only); eddy vorticity grows ×132 from day 1 to day 6 |
| `jet instability, both hemispheres` | Galewsky jet mirrored into the south: mirror-image roll-ups | same IC, mirrored |
| `flow over a mountain (WS5)` | 20 m/s flow hits a 2 km mountain at 30N, 90W: a Rossby wave train spreads downstream (vorticity) | Williamson 5, 15-day numbers above |

The forcing presets all start from the `rest` test case, set the speed to 4 steps per frame (about 1.7 model days per second, so day 90 takes about a minute) and apply `terrain: false`; each switches forcing on with the values below. Every other preset switches forcing off.

| Preset | What to look for | Numbers |
|---|---|---|
| `equinox jets (radiative forcing)` | Map, wind speed (gain 7): two mirror-image westerly jets near 60 N/S grow from nothing; smooth and stable | 5000 m, ΔH 3000, τ 10/20 d; jet 15.6 m/s at day 10, 25.7 at day 30, 28 steady from day 90 |
| `solstice: one strong winter jet` | Map, wind speed: sun at 23.5 N. One strong jet in the winter (south) hemisphere, almost nothing in the summer one | same defaults; ~52 m/s at 40 S, easterlies < 1 m/s in the summer hemisphere (day 60) |
| `tidally locked planet (point sun)` | Globe, h anomaly: a fixed sun at 180 E; a warm bright day side, a dark night side and poles, steady in about 10 days; switch to wind speed for the circulation | 1000 m layer, ΔH 600, τ_rad 1 d, τ_drag 5 d (the 5000 m / 10-day defaults give an almost invisible day-night contrast, 5 m between day and night on the equator); h' −150…+265 m, winds up to 41 m/s |
| `diurnal cycle (moving sun, 24 h day)` | Map, h anomaly (gain 40, speed 1): a yellow dot (the sun) moves west across the map and the warm patch moves with it, a tongue under the sun and a broader lobe trailing east; one lap per 2.4 s of real time. Swing is small: relaxation-limited | 1000 m, ΔH 600, τ 1/5 d, 24 h day; ±45 m on the equator |
| `slow day (10-day diurnal cycle)` | Map, h anomaly (gain 12, speed 4): same planet with a 10-day day; two warm lobes under the sun travel with it, 3x larger swing; wind speed shows a band trailing east | same, day 240 h; ±137 m; one lap per ~6 s |
| `sun-driven moisture (coupled)` | Globe, tracer q: equinox forcing with moisture coupled to the height field; the moist belt follows the warm tropics and dry air sits over the cold poles; try the season slider (the wet belt moves into the summer hemisphere) | defaults + coupling; q after 30 days: tropical plateau, high latitudes dry |

The precipitation presets (T15) all use the precipitation-rate display, moisture on (evaporation 0.05, precipitation 2 per hour, q_sat 1, latent heating 0) and speed 4. The moisture model has no vertical motion or convergence, so rain only appears where air is carried into a place that holds less water (cooler, or a falling q_sat): classic orographic rain and an ITCZ are **not** reproduced, and the descriptions say so. Numbers are measured on the float64 CPU harness (`tests/precip-demos.test.mjs`).

| Preset | What to look for | Numbers |
|---|---|---|
| `rain around a mountain (WS5)` | Globe, gain 2, terrain overlay: from day 3 the mountain is DRY and a heavy rain patch sits just downstream (east); upwind is unremarkable. The flow is pushed around the mountain; poleward-turning air cools and rains | rate in 20-45N boxes: mountain 0.3x the latitude mean, upwind 1.0x, lee 2.1x (lee/upwind 2.0-2.4 over days 3-10, same at T63); corr(rain anomaly, meridional wind) 0.9 |
| `rain follows the sun (10-day day, coupled)` | Map, gain 1: two rain patches either side of the equator follow the westward sun but trail it by about 2 days (east of the yellow dot); the day side gets twice the night side. Needs ~10 days | precipitation-weighted longitude 74-75 deg east of the subsolar point, steady (range 0.3 deg); concentration 0.73, day/night 1.95; uncoupled 0.33 and 1.34. A static sun (coupled): within 12 deg, day/night 2.3 (uncoupled 0.7) |
| `seasonal rain belt (solstice, coupled)` | Map, gain 3, ~30 days: a smooth gradient of rain that increases toward the warm summer side, NOT a narrow tropical belt; the summer pole is the wettest place. Move the season slider to watch it follow the sun | day 30-40: north half 67% of the rain (50% at equinox), rain-weighted latitude +11 deg (0 at equinox), P(60N)/P(60S) 8.5; wettest latitude 82 N |
| `rain along the jet roll-up (Galewsky)` | Globe, gain 3: day 1 dry, then a smooth zonal pattern; as the jet wave rolls up (days 3-6) the rain breaks into wet and dry patches following the meanders (wet where air flows poleward). The latent-heating slider has no visible effect | eddy rain x49 from day 2 to 6, corr with meridional wind 0.84-0.98; lambda 1500 m (slider max) changes eddy vorticity by 3% at day 6 |

Williamson case 2 is available as an initial condition (not as a scenario) and should look completely steady.

---

## Parameter recipes (flat model)

These recipes use the flat geometry with `layers: 1-slab`. Each is for the **linearized** model, so everything below is a linear wave or balanced-flow phenomenon.

### 1 — Pure gravity waves

The unforced, non-rotating SWE. A Gaussian bump radiates an outward ring; with periodic BCs the ring wraps and interferes with itself.

```
scheme: Lax-Friedrichs or RK4
H:      0.25    (c = 0.50)
f:      0
A_eq:   0
β:      0
display: raw h, gain 3
speed:  2–5
```

Run LF and RK4 back-to-back to see numerical diffusion: the ring stays sharp in RK4 and visibly smears in LF. (The `gravity waves` preset is this recipe.)

### 2 — Geostrophic adjustment (f-plane)

With Coriolis active, the ring radiates outward but a geostrophically balanced vortex is left behind. Its size is the Rossby deformation radius `L_R = c/f`.

```
scheme: RK4
H:      0.25    (c = 0.50)
f:      0.05    (L_R = 10 grid cells)
A_eq:   0
β:      0
display: vorticity, gain 8–30
speed:  5
```

Try f = 0.10 (L_R = 5, a tight compact vortex) and f = 0.02 (L_R = 25, the vortex nearly fills the domain).

### 3 — Thermal-wind jets (use RK4)

Newtonian relaxation drives h toward h_eq (warm middle row, cold edges). With Coriolis, the meridional h gradient is balanced by a zonal flow, the **thermal wind relation**. This is a balanced linear response (a steady forced state), not an instability. Zonal banding appears where the meridional gradient of h_eq is largest (j ≈ 64 and j ≈ 192). It takes hundreds of time units to spin up.

```
scheme: RK4        (LF is unstable for f ≥ 0.08, see Numerics)
H:      0.25
f:      0.05
A_eq:   0.40
τ:      200–300
β:      0
ν₄:     0.01
display: vorticity, gain 15–20
speed:  10–15
```

Run for ~2000–5000 time units (a few minutes at speed 10). Zonal banding should emerge in the vorticity field.

### 4 — Rossby waves (use RK4)

Rossby waves exist because of the planetary vorticity gradient β = ∂f/∂y:

```
ω = −β·kx / (kx² + ky² + L_R⁻²)
```

Phase propagates **westward** at all wavelengths; longer waves are faster.

```
scheme: RK4        (LF grows without bound for β ≥ 0.01)
H:      0.25
f:      0.05
A_eq:   0.40
τ:      200
β:      0.010–0.020
ν₄:     0.01
display: vorticity, gain 20–30
speed:  10
```

Look for westward-propagating cyclone/anticyclone patterns in the vorticity display. Because the model is linear, the jets from recipe 3 do **not** become unstable and meander (no Rayleigh-Kuo instability, no wave-wave interaction): what you see are linear Rossby waves of the adjusted state. For a genuinely unstable jet use the Galewsky preset on the sphere. The `Rossby waves` preset is a cleaner version with a pre-checked drift.

---

## Architecture

```
index.html             controls markup (all sliders, rows, selects)
vite.config.js         base path /webgpu-shallow-water-sim/
src/
  main.js              UI wiring, WebGPU init, RAF loop, scenarios (presets), geometry-driven control visibility
  perturb.js           Click-to-perturb maths (Gaussian spectrum with zero mean, map / globe picking), pure JS
  perturb-controls.js  Click / tap detection for click-to-perturb (drag, double-click, shift, long-press rules)
  sim.js               Scheme-agnostic core: owns geometry/tracer/renderer, params staging, tick/render/reset
  params.js            Params uniform layout (JS side); shaders/params.wgsl is the WGSL side
  swe-state.js         Two ping-pong state buffers + IC upload (geometry supplies the IC)
  render.js            Fullscreen render pipeline, view selection (map/globe)
  camera.js            Globe camera maths (orbit, inertia, ray casting, view uniform)
  camera-controls.js   Pointer/wheel/touch handlers for the camera (DOM only)
  tracer-state.js      Tracer buffers and per-tick dispatches (advect, reduce, apply, mean P)
  tracer-physics.js    Moisture constants (GAMMA, RH_CRIT), Tproxy, q_sat, sources (float64 reference)
  tracer-sl-cpu.js     Float64 semi-Lagrangian reference + sphere row table (tests)
  geometries/
    index.js           Registry: { flat, sphere }
    flat.js            Flat torus geometry + flat presets
    sphere.js          Sphere geometry (resolution table, test cases, presets, views, sliders)
    sphere-ic.js       Sphere initial conditions (Williamson 2/5, bump, R-H, Kelvin, Galewsky)
    moisture.js        What the moisture switch hides (controls, display modes)
  schemes/
    lax-friedrichs.js  LF: 1 compute pipeline, 2 bind groups, no temp buffers
    rk4.js             RK4: 5 pipelines, 3 temp buffers, 8 compute passes per step
    spectral-swe.js    Sphere RK4 + spectral filter (GPU), wraps the kernels below
    latent.js          Latent-heating source bindings (precip + mean P) for the flat schemes
  spectral/
    fft.js / fft.wgsl          Batched real FFT along longitude (power-of-two, 64-512)
    legendre.js / .wgsl        Gauss-Legendre transform (batched matmul)
    sht.js / sht.wgsl          Spherical harmonic transform: analysis/synthesis, div/curl
    swe-sphere.wgsl            Fused spectral SWE kernels (tendency + RK4 stage + filter)
    *-cpu.js                   Float64 CPU references (fft, legendre, sht, swe-sphere, balance)
  shaders/
    params.wgsl        Shared Params struct
    compute.wgsl       Flat LF step (flux + Coriolis + relaxation + latent source)
    rhs.wgsl           Flat centred-difference tendency for RK4
    blend.wgsl         RK4 stage blending / accumulation (4 entry points, 1D dispatch)
    render.wgsl        Flat fullscreen quad + colormap (display modes 0-8)
    sphere-display.wgsl  Shared sphere display code (modes, colormap, sampler, graticule)
    render-sphere.wgsl   Equirectangular map view
    render-globe.wgsl    Ray-cast 3D globe view
    tracer.wgsl / tracer-sphere.wgsl   Semi-Lagrangian advection (flat / sphere)
    tracer-post.wgsl   Mass fixer reduce/apply, sources, precipitation, mean P
tests/                 Node tests (*.test.mjs) and browser GPU pages (*.html); see Testing
scripts/check-flat.mjs One-command flat regression check (headless Chrome)
docs/                  PLAN-spherical.md, SPEC-T7-sphere-swe.md, SPEC-T8-tracers.md
.github/workflows/deploy.yml   Builds and deploys main to GitHub Pages
```

### Geometry plug-in interface

A geometry (`src/geometries/<id>.js`, registered in `index.js`) is an object:

```
{ id, label, nx, ny, wrapY, dt, metricBuf, createState(), schemes, defaultScheme,
  renderConfig, hiddenControls, destroy(), ... }
```

Required: `nx, ny` (grid), `wrapY`, `metricBuf` (4 f32 per row: dx_eff, dy_eff, cosφ, f_row), `createState()` (returns the SWE state with `uploadIC(sigma)`), `schemes` (name → factory), `defaultScheme`, `renderConfig.wgsl`. Optional members used by `sim.js` and `main.js`: `dt` (model seconds per step), `supportsTracer`, `tracer` (`{ wgsl, rateScale, radius, table, rowInfo }`), `presets`, `defaultGain` / `defaultGainFor(mode)` / `gainRange`, `hiddenControls` (ids hidden while active; may be a getter), `sliders` (re-purpose or supply sliders: sphere H → mean depth, Ω), `displayModes`, `testCases` / `setTestCase`, `views` / `defaultView` (map / globe), `latentHeating` (λ slider range), `moistureControls` / `moistureModes`, `formatTime`, `statusInfo`. Geometry-specific behaviour lives in these objects, not in `if (id === ...)` checks. A geometry switch rebuilds all buffers and resets state; scheme and layer switches keep state.

### Scheme interface

Schemes are registered per geometry (flat: `lax-friedrichs`, `rk4`; sphere: `spectral-swe`). Each factory returns:

```
{ tick(encoder, substeps), readBuf, setCur(c), destroy() }   // plus setLambda / refreshCoriolis on the sphere
```

`readBuf` is the index of the state buffer holding the latest state; `setCur` sets it (flat) or, for `setCur(0)` on the sphere, re-analyses the IC in `bufs[0]`. Switching schemes at runtime preserves the current state buffer. New schemes only need a new file in `src/schemes/` and an entry in the geometry's `schemes`.

### Params uniform

One 80-byte (20 × 4) uniform shared by all shaders (`src/params.js` ↔ `src/shaders/params.wgsl`, slot for slot):

| index | type | field |
|---|---|---|
| [0] | u32 | width |
| [1] | u32 | height |
| [2] | f32 | dx |
| [3] | f32 | dt |
| [4] | u32 | step |
| [5] | f32 | f (base Coriolis) |
| [6] | f32 | H (upper layer depth H₁) |
| [7] | f32 | ν₄ (hyperdiffusion, RK4 only) |
| [8] | f32 | A_eq (thermal forcing amplitude) |
| [9] | f32 | τ (relaxation timescale) |
| [10] | f32 | β (beta-plane) |
| [11] | f32 | gain (colormap scale) |
| [12] | u32 | mode (display mode 0-8) |
| [13] | f32 | H₂ (lower layer depth) |
| [14] | f32 | g′ (reduced gravity) |
| [15] | u32 | layerMode (0 = single layer, 1 = two layers) |
| [16] | f32 | q_sat (render normalisation: equatorial q_sat) |
| [17] | f32 | h_ref (sphere render: area-mean depth of the IC, m) |
| [18] | f32 | λ (latent heating, flat LF/RK4; sphere uses its own uniform) |
| [19] | u32 | palette (render colour palette index, `src/palettes.js`; 0 = default) |

### State buffers

- **Flat:** two ping-pong buffers, each `[h1 | u1 | v1 | h2 | u2 | v2]`, 65536 f32 per block. The scheme alternates read/write buffers.
- **Sphere:** one active buffer `[h | u | v | ζ | h_s | f]`, 8192 f32 per block (details above). The scheme owns its spectral state (ζ, δ, Φ′ coefficients, RK4 work buffers); `readBuf` is always 0.
- **Tracer (both):** `q` ping-pong buffers, a precipitation-rate buffer, an accumulated-precipitation buffer and a small diagnostics buffer (`[pre, post, scale, mean P]`), one f32 per cell.

---

## Testing

There are node tests that need nothing else, one flat regression command that needs the dev server and Chrome, and browser pages that run on the GPU.

### Node tests (no GPU, no server)

Run from the repo root. Timings are from the machine used for this README.

| Command | What it checks | Time |
|---|---|---|
| `node tests/fft.test.mjs` | CPU FFT vs naive DFT, round trip | < 1 s |
| `node tests/legendre.test.mjs` | Gauss-Legendre nodes, P_l^m tables, round trips, Laplacian eigenvalues | < 1 s |
| `node tests/sht.test.mjs` | Spherical harmonic transform on analytic fields | < 1 s |
| `node tests/camera.test.mjs` | Globe camera maths | < 1 s |
| `node tests/perturb.test.mjs` | Click-to-perturb: spectrum has exactly zero mean and reproduces the Gaussian (T42), width law = the bump IC, map and globe picking round trips, limb / outside-the-disc clicks | < 1 s |
| `node tests/sphere-ic.test.mjs` | Sphere ICs vs the CPU solver's; every case at T63 / T85 consistent with T42 | ~2 s |
| `node tests/latent.test.mjs` | Latent-heating source maths | ~2 s |
| `node tests/forcing.test.mjs [--long]` | Insolation, equilibrium spectrum (also at T63 / T85), relaxation / drag e-folding, mass, stability; `--long` adds the 100-day spin-ups (gradient-wind balance, jet speeds) | ~35 s (`--long` ~4 min more) |
| `node tests/swe-sphere.test.mjs` | Spherical SWE CPU solver: gravity-wave dispersion, Williamson 2 and 5 (numbers above); T63 / T85 smoke (WS2, WS5 mass) and 1-day WS5 convergence | ~85 s |
| `node tests/sphere-demos.test.mjs [--quick]` | Balanced ICs, R-H drift, Kelvin speed, Galewsky growth, adjustment (preset numbers) | ~60 s (`--quick` skips the multi-day runs) |
| `node tests/tracer.test.mjs` | Semi-Lagrangian advection (Williamson 1, flat translation), q_sat, moisture budget, mass fixer | ~150 s |

All of these printed `PASS` / `all checks passed` when run for this README.

### Flat regression snapshot (`npm run test:flat`)

```bash
npm run dev          # in one terminal (default port 5173)
npm run test:flat    # in another: node scripts/check-flat.mjs
```

Runs `tests/flat-snapshot.html` headlessly, which advances the flat model 200 steps for four cases (LF/RK4 × 1/2 layers, fixed physics from `tests/flat-cases.js`) and compares FNV-1a hashes of every field, plus sample values, against `tests/flat-snapshot.json`. The expected result is `PASS (bit-exact)`. Requirements: the Vite dev server running (override the URL with `DEV_URL`), and a Chrome/Chromium with WebGPU: Chrome for Testing in `~/.cache/puppeteer/chrome/...` (the script looks for the macOS arm64 build), `/Applications/Google Chrome.app`, or the path in `CHROME_BIN`. Node 22 or later is needed (it uses the global `WebSocket`).

The flat model is the regression anchor of this project: **the flat SWE fields must stay bit-exact across changes** (tracer entries are the only ones that have been regenerated on purpose, after verifying every SWE-field hash was unchanged). Update the snapshot only when a flat change is *intended* to alter output, and say why in the commit:

```bash
npm run test:flat:update   # rewrites tests/flat-snapshot.json from the current GPU
```

The snapshot is GPU-dependent in principle (it records `meta.gpu`); regenerate on the machine you compare on if you change adapters.

### Browser GPU pages

These pages exercise the real WebGPU code and are served by the dev server. Open them in a WebGPU-capable browser at `http://localhost:5173/webgpu-shallow-water-sim/tests/<page>.html` and wait; results are printed into the page (`#out`). The pages that end with a line `RESULT: PASS` are passing; `RESULT: FAIL ...` or `RESULT: ERROR` is not (`fft-gpu.html` ends with `ALL PASSED`, and `flat-snapshot.html` ends with `DONE PASS` in its status line). Several page headers mention a headless runner script (`run-page.mjs`); that runner lives outside the repo (in `/tmp`) and is **not** available, so open the pages in a browser, or adapt `scripts/check-flat.mjs`, which shows how to drive a page via headless Chrome and the DevTools protocol. (For this README all pages above except `flat-snapshot.html`, `flat-longrun.html` and the full-length `swe-sphere-gpu.html` were driven with such an ad hoc runner and ended in PASS; `swe-sphere-gpu.html` was run with `?quick=1`.)

| Page | Checks | Notes |
|---|---|---|
| `fft-gpu.html` | GPU FFT vs CPU, n = 64-512 | |
| `legendre-gpu.html` | GPU Legendre transform vs CPU | |
| `sht-gpu.html` | GPU spherical harmonic transform vs CPU | |
| `swe-sphere-gpu.html` | GPU spherical SWE vs the CPU solver, stage by stage; WS2 and WS5; T63 / T85: IC analysis, one step and 1 day of WS5 vs CPU, WS2, mass | `?quick=1` skips the long runs; the full run is longer |
| `tracer-gpu.html` | GPU tracer vs float64 reference; Williamson 1 (also at T63 / T85, with the mass fixer) | several minutes |
| `latent-gpu.html` | Latent-heating feedback, flat and sphere | |
| `globe-gpu.html` | Globe vs map pixel equivalence, seam and pole checks | |
| `geometry-switch.html` | Flat → sphere → flat leaves flat bit-identical; no buffer leaks | also prints frame timings |
| `forcing-gpu.html` | Radiative relaxation + drag kernel vs the CPU reference; forcing-off bit-exactness; stability; no leaks; T63 / T85 forced step and 1 day vs CPU; diurnal (moving sun) kernel vs CPU at T42 (3 days), T63, T85, step-index and toggle checks | |
| `forcing-sim.html` | Sim-level forcing (T13c) and diurnal cycle (T13b): defaults, enable/disable returns to the unforced trajectory, settings kept across reset / scheme / geometry / resolution round trips, DeltaH bound, moisture coupling, sun longitude vs the f64 formula at T42/T63, day-length re-anchoring, 26 switches without leaks | |
| `moisture-toggle.html` | Moisture off is bit-identical to moisture on with λ = 0; no tracer pass while off | |
| `perturb-gpu.html` | Click-to-perturb on the GPU: bump at the right place and size (T42/T63/T85), mass unchanged, 1 model day vs the float64 CPU solver, linearity, forcing / moisture on, lazy buffer, 25 inject + resolution switches without leaks | ~1 min |
| `perturb-e2e.html` | Click-to-perturb end to end with pointer events on the real page (map, globe, drag, double-click, shift, touch tap / long-press), the advanced group and the `(custom)` scenario behaviour | ~1 min |
| `sphere-presets.html` | Every preset (both geometries) applies the expected controls and stays finite; resolution switches keep every setting, all presets at T85, 30 resolution / geometry switches without leaks | embeds the real page |
| `flat-demos.html` | Flat GFD presets against linear theory; `?only=kelvin` etc. runs one | long (15 checks) |
| `flat-snapshot.html` | The page behind `npm run test:flat` | normally run via the script |
| `flat-longrun.html` | Long-run grid-scale diagnostic (T14); passes if max abs h₁ stays bounded; query parameters in the file header | long; diagnostic |

---

## Roadmap and status

- [x] Stage 0–2 — WebGPU bootstrap, ping-pong buffers, periodic BCs
- [x] Stage 3 — Linearized SWE, gravity waves, Lax-Friedrichs
- [x] Stage 4 — Coriolis, geostrophic adjustment, Rossby radius display
- [x] Stage 5 — RK4, thermal forcing, beta-plane, hyperdiffusion, vorticity display
- [x] Stage 6 — Two-layer SWE (**flat only, linearized**: internal and barotropic waves, no instability)
- [x] Stage 7 — Tracer advection + precipitation (now semi-Lagrangian, both geometries)
- [x] Geometry interface and flat refactor (bit-exact regression kept)
- [x] Spectral spherical-harmonic SWE solver (T42, RK4), Williamson 2 and 5
- [x] Sphere tracers, q_sat(T) moisture physics, precipitation displays, mass fixer, latent-heating feedback
- [x] 3D globe rendering and camera
- [x] GFD demo presets and test cases for both geometries (adjustment, Kelvin, Rossby-Haurwitz, Galewsky)
- [x] Moisture on/off switch (basic SWE mode)
- [x] Flat LF checkerboard fix (relaxation on the averaged h₁)
- [x] Run-time sphere resolution (T42 / T63 / T85) with measured dt limits

### Known limitations / backlog

- **Flat is linear and will stay so.** A nonlinear flat option is not planned; nonlinear dynamics (instabilities, eddies, steepening) live on the sphere.
- **Sustained jets, but no eddies (T13).** With forcing on, a resting sphere spins up broad zonal jets that stay steady. They are stable at the defaults (no weather, no baroclinic or barotropic eddies): getting eddies would need narrower jets (a sharper equilibrium profile, weaker drag) or stirring. The point sun is prescribed (frozen, or moving with the diurnal switch; no seasonal cycle). In the single layer the temperature is the height field, with no vertical structure, no albedo and no land/ocean contrast.
- **Tracer-physics backlog** (from `docs/SPEC-T8-tracers.md`, "Deferred"): better sphere advection accuracy (a longer or decoupled tracer step, a conservative flux-form scheme with polar handling, a less peak-clipping limiter); unify the flat and sphere tracer display mapping; evaporation over land/ocean masks and wind-dependent surface fluxes; humidity-dependent precipitation efficiency, re-evaporation of rain and a heating profile instead of a layer mass source; vertical structure (a two-layer tracer with convergence-driven precipitation); phone profiling of the tracer pass.
- **The Kelvin wave is faint on the globe at the default gain.** The `Kelvin wave` preset uses a gain of 200 for h (the signal is about 10-13 m on a 500 m layer); raise the gain slider if you build your own variant.
- **Phone performance is unmeasured.** T42 (8192 cells) was chosen to be lighter than the 256 × 256 flat grid, but there is no phone measurement; the T63 / T85 phone numbers above are extrapolations. Safari and iOS are untested.
- LF is only usable for small `f_eff·dt` (see Numerics); an exact-rotation Coriolis would fix it but changes the bit-exact flat output (explored in `tests/flat-longrun.js`, not applied).
- Interactive forcing, topography editing, and primitive equations remain ideas, not plans.

### Contributing / how this was built

The spherical/spectral work was planned and specified in `docs/` before it was implemented: [`docs/PLAN-spherical.md`](docs/PLAN-spherical.md) is the project plan with task status and the design decisions, and the spec documents [`docs/SPEC-T7-sphere-swe.md`](docs/SPEC-T7-sphere-swe.md) (spectral solver, including corrections found while implementing it and measured results) and [`docs/SPEC-T8-tracers.md`](docs/SPEC-T8-tracers.md) (tracer, physics, latent heating, decision log) record how the numbers above were obtained. When a spec and the code disagree, the code and the tests are the reference. Changes to the flat model should pass `npm run test:flat` unchanged.
