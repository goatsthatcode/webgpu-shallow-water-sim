# T13 spec: radiative forcing, drag, diurnal cycle (sphere)

Status: DRAFT (user-approved scope: steady sun first, diurnal cycle as a follow-on behind a switch, land mask deferred).

## Physics (single-layer sphere SWE, spectral scheme)

State Phi' (geopotential perturbation, area-mean 0 conserved), zeta, delta.

1. **Newtonian radiative relaxation toward an insolation-driven equilibrium**
   `dPhi'/dt = ... - (Phi' - Phi_eq') / tau_rad`, where `Phi_eq' = Phi_eq - areaMean(Phi_eq)` so the (0,0) coefficient stays exactly 0 (mass conserved, same property as latent heating).
   `Phi_eq(lat, lon) = g * DeltaH * Qhat(lat, lon)`, Qhat = normalised insolation, DeltaH = equilibrium height contrast (m), default chosen so thermal-wind jets are a few tens of m/s.
2. **Insolation modes** (select by a flag):
   - `zonal-mean` (default): diurnally averaged insolation for solar declination delta (season): `Q = (1/pi) (h0 sin(lat) sin(delta) + cos(lat) cos(delta) sin(h0))`, `h0 = acos(-tan(lat) tan(delta))` clamped for polar day/night. Zonally symmetric -> Earth-like jets.
   - `point-sun`: `Q = max(0, sin(lat) sin(delta) + cos(lat) cos(delta) cos(lon - lon_s))` (fixed subsolar longitude lon_s, tidally-locked day side).
   - Diurnal cycle (T13b) = point-sun with lon_s advancing at the planet's rotation rate relative to the sun (switch-controlled; day length parameter).
3. **Linear drag** on the winds (Rayleigh friction): `d zeta/dt -= r zeta`, `d delta/dt -= r delta`, r = 1/tau_drag (not applied to l=0; zeta/delta have no l=0 anyway).
4. **Time stepping:** operator splitting after the RK4 step (like the existing spectral filter), exact exponential factors: `Phi' <- Phi_eq' + (Phi' - Phi_eq') e^{-dt/tau_rad}`, `zeta, delta <- e^{-dt/tau_drag} (zeta, delta)`. Unconditionally stable. Phi_eq' is stored as a SPECTRAL buffer (analysed on the CPU with the existing SHT when parameters change; for the moving sun in T13b, rotate the m-th coefficients by exp(-i m dlon) on the GPU per step — exact and cheap).
5. **Bit-exactness:** with forcing off (switch off or both taus infinite) nothing is encoded; the existing sphere results must be unchanged (compile the forcing kernel in a separate pipeline lazily, as was done for latent heating).
6. **Moisture coupling (T13c):** optional switch: use the evolving temperature proxy T = (h - mean)/DeltaH-scale in q_sat instead of the static -cos shape, so evaporation/precip follow the sun. Static profile remains the default when forcing is off.

## Stages
- **T13a (Opus):** physics in CPU reference (swe-sphere-cpu.js) + GPU scheme (spectral-swe.js / swe-sphere.wgsl), no UI. Tests: mean conserved to roundoff; from rest, Phi' relaxes to Phi_eq' with e-folding tau_rad (single-mode check); drag decay rate; steady zonal-mean forcing spins up zonal jets in thermal-wind balance (compare u(lat) with g/f dh/dy within a few %) and persists; GPU matches CPU; forcing-off bit-exact (sphere GPU page numbers unchanged); stability for tau down to ~1 h.
- **T13c (Sonnet):** UI controls (forcing switch, mode, DeltaH, declination/season, lon_s, tau_rad, tau_drag), presets (e.g. 'equinox jets', 'summer hemisphere', 'tidally locked'), moisture coupling switch, README, display of the equilibrium field optional.
- **T13b (follow-on):** diurnal cycle switch (moving subsolar point, day length control, spectral phase rotation).

## T13a results

### Files
- `src/spectral/forcing.js` (new, plain JS, node + browser): insolation formulas, `insolationGrid`, `equilibriumPhiSpec(sht, opts)`, `buildPhiEqSpec({T, nlat, nlon, a, ...opts})` (cached CPU SHT; what the UI calls), `forcingFactors`, `FORCING_DEFAULTS`, `QREF`, `DEG`.
- `src/spectral/swe-forcing.wgsl` (new): `apply_forcing`, one thread per triangular coefficient, own shader module.
- `src/spectral/swe-sphere-cpu.js`: option `forcing`, `sw.setForcing`, `sw.applyForcing`, IC `'rest'` (`{depth}`).
- `src/schemes/spectral-swe.js`: `setForcing`, `forcingEnabled`, `forcing`; debug `encodeForcing`, `forcingBuffer`.
- Tests: `tests/forcing.test.mjs` (node; `--long` adds the 100-day spin-ups, ~3.5 min), `tests/forcing-gpu.html/.js`.
- Not touched: `sim.js`, geometries, UI, render. T13c has to add the sim/UI hook (see API below).

### Formulas and normalisation (fills in what the draft above left open)
- Insolation in units of S0, angles in radians. `zonal-mean`: `Q = (h0 sin(lat) sin(delta) + cos(lat) cos(delta) sin(h0))/pi`, with `x = -tan(lat) tan(delta)`, `h0 = 0` if `x >= 1` (polar night, Q = 0), `h0 = pi` if `x <= -1` (polar day, Q = sin(lat) sin(delta)), else `acos(x)`. `point-sun`: `Q = max(0, sin(lat) sin(delta) + cos(lat) cos(delta) cos(lon - lon_s))`.
- **Normalisation:** `Qhat = (Q - areaMean(Q)) / Qref`. Qref is FIXED per mode: the equinox peak-to-trough range, `1/pi` for zonal-mean and `1` for point-sun. So **DeltaH is the equilibrium height contrast at equinox**: equator minus pole for zonal-mean, subsolar point minus night side for point-sun. Qref does not depend on delta, so the seasonal change is physical: at the solstice the zonal-mean grid contrast is 1.25 DeltaH. The summer pole gets 0.398 S0, the equator 0.292 S0 and the winter pole 0. In practice the area mean is removed by analysing `g DeltaH Q/Qref` and zeroing (0,0), because the (0,0) coefficient is exactly the Gaussian-quadrature area mean. Im of the m = 0 coefficients is zeroed too. The T42 truncation of the kinked fields overshoots (Gibbs): equinox zonal-mean h_eq' spans -747..+214 m per 1000 m DeltaH; point-sun spans -254..+751 m.
- **Split step, once per step, AFTER the hyperdiffusion filter** (CPU: `applyForcing(applyFilter(RK4))`; GPU: one dispatch after the 4th `fwd_tend`, which updates and filters s_n in place, and before the synthesis of s_{n+1}, so the output grid shows the forced state). Written as `Phi' -= k_r (Phi' - Phi_eq')` and `zeta, delta -= k_d (zeta, delta)`, with `k = 1 - e^{-dt/tau} = -expm1(-dt/tau)` computed in f64. Storing k rather than e^{-dt/tau} in f32 keeps the decay rate f32-accurate for tau >> dt: the GPU's apparent tau_drag is 2400.19 h for 2400 h. k = 0 (tau <= 0, null, Infinity) leaves the field exactly unchanged. Phi_eq'_00 = 0, so Phi'_00 stays exactly 0.
- Forcing-off bit-exactness follows the T8d latent-heating pattern. The CPU does no arithmetic at all (`sw.forcing === null`). The GPU uses the unchanged T7b step list (20 dispatches). The forcing module, pipeline and buffer are created only on first use. "Off" means `enabled: false` OR both taus infinite.

### Verification (all numbers from the tests)
- Insolation closed form vs a direct 200000-point time average of max(0, cos zenith): max |diff| 1.3e-11 S0 over 90 (lat, delta) pairs (lat -90..90 incl. +-89.9, 66.5, 67; delta 0, +-23.44, 10, 45). Exact polar-night zero and polar-day limit confirmed. Zonal mean of the 128-longitude point-sun grid == daily mean to 2.8e-5.
- Phi_eq' == analysis of `g DeltaH (Q - mean)/Qref`: rel 1e-14; (0,0) and Im(m=0) exactly 0.
- Split step alone, CPU, 500 steps: rel 3e-16 vs exact exponentials. GPU kernel alone: rel <= 1.1e-6 after 500 steps (f32).
- Mass, full model, WS5 + point-sun forcing (tau 1 d, 1 day): Phi'_00 exactly 0 every step, grid-quadrature mass drift 7.9e-15 (CPU). GPU: Phi'_00 exactly 0 over 10 days.
- Single mode (2,1) relaxation from rest with dynamics running (depth 100 m, tau_rad 1 h, 3 tau): max deviation from eq (1 - e^{-t/tau}) is 0.19 % (CPU and GPU), GPU vs CPU 5e-8 of |eq|. With tau_rad 6 h the projection at t = tau is 0.627 for depth 100 m and 0.579 for depth 1000 m (pure relaxation 0.632; the difference is the gravity-wave / adjustment response, larger for deeper layers).
- Drag: a balanced zonal (3,0) vorticity flow with tau_rad = tau_drag = 1 d, Phi_eq' = 0, decays as e^{-t/tau}: zeta_30 within 0.20 %, Phi' within 0.81 % over 3 d. Drag-only GPU kernel: rel 2e-7.
- GPU vs CPU: one forced step from the WS5 day-1 state rel <= 8.5e-7; forcing increment (forced - unforced) rel 4e-7 (Phi'), 3e-6 (zeta). 10 days, rest + defaults: rel zeta 1.8e-6, delta 8.9e-6, Phi' 7.1e-7, max |dh| 2e-4 m. 10 days, WS5 + point-sun: rel <= 4.3e-5, max |dh| 1.6e-3 m.
- Stability at dt = 600 s: all 25 combinations of tau_rad x tau_drag in {1 h, 6 h, 1 d, 10 d, 100 d} stay finite over 10 days (GPU, WS5 + DeltaH 2000 m), as do 15 combinations on the CPU over 2 days. No NaN anywhere, as expected from exact exponentials.
- Forcing off: `tests/swe-sphere-gpu.html` and `tests/latent-gpu.html` output is textually identical to before T13a (timing lines excluded; WS5 day-15 l2 4.428e-7 etc.). The GPU WS5 300-step output hash is unchanged (16f20543) after a forced run + disable. Never-enabled, disabled-after-use and infinite-tau schemes are bit-identical. The node swe-sphere / latent / sphere-demos / tracer tests pass and `npm run test:flat` is bit-exact.
- Cost: one dispatch of ceil(NTRI/64) = 15 workgroups per step; not measurable against ~0.14 ms/step. Changing taus uploads 16 bytes; a new Phi_eq' uploads 7.6 kB.

### Spin-up from rest (T42, dt 600 s, CPU, non-zonal noise seeded in Phi')
Equinox, zonal-mean, depth 5000 m, DeltaH 3000 m, tau_rad 10 d, tau_drag 20 d (the defaults). The zonal jet (NH = SH) reaches 15.6 m/s at day 10, 22.6 at day 20, 25.7 at day 30, 27.6 at day 50 and 28.01 m/s at 60 deg from day 90 on (steady). The tropics flatten: h is nearly uniform equatorward of ~15 deg and u(eq) ~ 0.05 m/s. The h range is 3266..5367 m.
- **Balance:** zonal-mean u vs the sphere's gradient wind `u (f + u tan(lat)/a) = -(1/a) dPhi/dlat`, with dPhi/dlat taken exactly from the model's spectral h. Max difference 0.03 % of max u over 20..85 deg (NH: 26.5 deg 13.41 vs 13.42, 48.8 deg 26.44 vs 26.44, 60 deg 28.01 vs 28.02). The plain geostrophic estimate `-(g/(f a)) dh/dlat` from the draft is NOT within a few %: it is ~1 % high at 60 deg for 5 m/s jets and ~6-11 % high for 30-60 m/s jets, because the curvature term matters. The relation also fails at the equator, where |diff| is 40 % of the tiny 0.07 m/s wind at 4 deg.
- **Jet speed vs DeltaH** (depth 5000 m, tau 10/20 d, day 100): 1000 m -> 9.3 m/s at 57 deg, 2000 -> 18.6 at 60, 3000 -> 28.0 at 60, 4000 -> 37.5 at 60. This is close to linear, ~9.3 m/s per 1000 m. Depth 3000 m, DeltaH 2500 m -> 25.0 m/s at 57 deg; depth 2000 m, DeltaH 1500 m -> 13.9 m/s at 63 deg. Strong forcing (depth 5000, DeltaH 6000, tau 5/30 d) gives 60.7 m/s at 49 deg with h down to 681 m.
- **tau dependence** (depth 5000, DeltaH 3000, day 100): (tau_rad, tau_drag) = (10, 20) d -> 28.0 m/s, ~90 % in 30 d; (20, 20) -> 23.6, not yet steady at 100 d; (10, 5) -> 17.4, steady by ~30 d; (15, 10) with DeltaH 4000 -> 27.5 at 66 deg. A shorter tau_rad relative to tau_drag realises more of the equilibrium gradient: in linear axisymmetric theory `h - (tau_rad/tau_drag) L_d^2 h_yy = h_eq`.
- **Stability:** in every run the eddy (non-zonal) KE decays monotonically. With noise 1e-3 m^2/s^2 it falls from 3.6e-10 at day 10 to 7e-16 at day 100. With noise 1 m^2/s^2 it falls from 1.4e-5 at day 30 to 7e-10 at day 100. So the forced jets stay zonal and steady and do NOT become barotropically unstable, even at 60 m/s. They are broad (the Rayleigh-Kuo criterion is not met) and are damped by drag. Getting eddies would need narrower jets, e.g. a sharper equilibrium profile or less drag. That is an open item if the demos want weather.
- **Solstice** (delta 23.44 deg, defaults): the winter (SH) jet reaches 52.4 m/s at 40.5 deg (27.3 at day 10, 46.5 at day 30). In the summer hemisphere the zonal-mean wind is easterly everywhere (max u = -0.99 m/s near the pole). That is correct for daily-mean insolation forcing, because the summer pole receives more than the equator (0.398 vs 0.292 S0) and so is the warmest point. Earth's summer westerlies come from physics this model lacks (albedo, eddies). Gradient-wind balance holds within 0.05 %. T13c's 'summer hemisphere' preset should expect one strong winter jet, not two jets.
- Point-sun (depth 5000, DeltaH 2000, tau 10/20 d, 60 d): a steady, stationary day/night pattern (non-zonal KE ~1.3 m^2/s^2, constant) with weak zonal-mean jets of 6.1 m/s at 60 deg. Only stability and mass were checked; the stationary-wave pattern has not been checked against theory.

### Defaults chosen (`FORCING_DEFAULTS`)
`mode 'zonal-mean'`, `declination 0`, `subsolarLon pi`, **DeltaH 3000 m**, **tau_rad 10 d**, **tau_drag 20 d**. Reasons: these give a ~28 m/s jet at mean depth 5000 m, close to the existing sphere cases (WS5 5960 m, bump 5960 m), reaching ~90 % in 30 model days (~36 s wall at 2 steps/frame and 60 fps). They keep h well positive (min ~3270 m) and leave the solstice winter jet at a realistic ~50 m/s. tau_rad = 10 d is the usual Held-Suarez-like value. tau_drag = 20 d is long enough that drag does not dominate the jet: 5 d cuts the jet to 17 m/s.
**DeltaH must scale with the layer depth.** The equilibrium needs depth > ~0.75 DeltaH (equinox) or ~0.79 DeltaH (solstice) at the cold pole, and more under strong forcing. Recommended slider bound: DeltaH <= 0.6 x mean depth. With the 500 m kelvin case, DeltaH 3000 would empty the polar layer.

### API for the UI task (T13c)
```js
import { buildPhiEqSpec, FORCING_DEFAULTS, DEG } from './spectral/forcing.js';
scheme.setForcing({
  enabled: true, tauRad: 10 * 86400, tauDrag: 20 * 86400,        // s; <= 0 / null / Infinity = that process off
  phiEqSpec: (ctx) => buildPhiEqSpec({ ...ctx, mode: 'zonal-mean', declination: 23.44 * DEG, subsolarLon: Math.PI, DeltaH: 3000 }),
});                                   // ctx = { T, nlat, nlon, a, g } of the scheme; or pass the Float32/64Array directly
scheme.setForcing({ tauRad: 5 * 86400 });   // partial update: re-uploads only the 2 rate floats
scheme.setForcing({ enabled: false });      // off: bit-identical unforced step list again
scheme.forcingEnabled; scheme.forcing;      // getters
```
`buildPhiEqSpec` costs ~0.7 ms at T42 in node (first call ~7 ms: Legendre tables). Re-call it only when mode, declination, lon_s or DeltaH change. The scheme is rebuilt on geometry or scheme switch (`sim.setScheme` / `setGeometry`), so T13c must keep the forcing settings in sim.js and re-apply them in `makeScheme`, like `setLambda`. The sphere geometry has no 'rest' test case yet. The CPU solver has `makeIC('rest', {depth})`; T13c can add one to `sphere-ic.js`, or use 'bump' with amplitude 0.

### Corrections to the draft
- T13a test "compare u(lat) with g/f dh/dy within a few %": use the gradient-wind relation instead (see above). Geostrophy is 6-11 % off for realistic jets.
- "Qhat = normalised insolation" was unspecified; defined above (fixed equinox-range Qref).
- Operator split position: after the filter (documented above). Both steps act per coefficient. The two orders differ by `k_r (1 - F_l) Phi_eq'_l` per step, with F_l the filter factor. That is ~1e-11 k_r Phi_eq' at l = 2 and only significant at high l, where Phi_eq' is tiny. So the choice is immaterial; forcing last makes the stored state exactly the relaxed one.
- T13b phase rotation: for lon_s advancing by dlon, `c_l^m <- c_l^m e^{-i m dlon}` (as stated) is correct for this layout (`f = sum c e^{i m lambda}`).

## T13c results (UI, presets, display, moisture coupling)

### Files
`src/sim.js` (forcing state + API, DeltaH bound, coupling switch), `src/main.js` + `index.html` (Row 6 controls, preset hook `forcing`), `src/geometries/forcing-controls.js` (control ids; flat hides all), `src/geometries/sphere.js` (presets, display modes 9/10, `meanDepth`), `src/geometries/sphere-ic.js` (case `rest`, depth 5000), `src/shaders/sphere-display.wgsl` (modes 9 wind speed, 10 zonal u, 40 m/s at gain 5), `src/tracer-state.js` + `src/shaders/tracer-post.wgsl` (`cs_apply_coupled`), `src/tracer-physics.js` (`coupledTproxy`, `K_COUPLE`, `T_OFFSET`), `src/tracer-sl-cpu.js` (`Tcell`), tests `forcing-sim.html/js` (new), `tracer-gpu.js`, `tracer.test.mjs`, `sphere-ic.test.mjs`, `sphere-presets.js`.

### sim API
`sim.forcing` ({ enabled, couple, mode, declination (deg), subsolarLon (deg), DeltaH (m), tauRad, tauDrag (days; Infinity = drag off) }), `setForcingEnabled / setForcingMode / setDeclination / setSubsolarLon / setDeltaH / setTauRad / setTauDrag / setCoupleMoisture`, `maxDeltaH` (0.6 x mean depth of the current IC, rounded to mm), `couplingActive` (forcing && moisture && switch && sphere), `onForcingChange` hook (the sim clamped DeltaH). Settings are re-applied by `makeScheme` (scheme rebuild, geometry switch back to the sphere) and survive `reset()`. Presets without a `forcing` field switch forcing off (values kept). Spectrum parameters (mode, declination, lon, DeltaH) rebuild Phi_eq' with `buildPhiEqSpec` and re-upload (~1 ms); taus only move the two rates.

### Moisture coupling: constants K_COUPLE = 0.4, T_OFFSET = 0.6
Tproxy = clamp(T_OFFSET + (h - h_ref)/(K_COUPLE DeltaH), -1.5, 1.5), h_ref = area-mean depth (Params.h_ref). Zonal-mean h' (CPU, T42, depth 5000, DeltaH 3000, defaults, equinox): equilibrium field +643 m equator / -2241 m poles (range 2884); spun up: day 10 +200/-889, day 30 +333/-1542, day 60 +364/-1714, day 90 +367/-1733 (range 2099). The static proxy has +1/-1 (range 2). The mean-free h' has the tropics at only +0.31 (area mean close to the broad flat tropical plateau), so the range alone is not enough: with K_COUPLE = 0.4 the range is 1.75 (spun up, -12%) / 2.40 (equilibrium, +20%), and T_OFFSET = 0.6 puts the equator at +0.91 / +1.14 and the poles at -0.84 / -1.27 (static +1 / -1). Without the offset q_sat at the equator would be half the static value. At day 30 the range is 1.56 (-22%, still spinning up). This deviates from the plain `(h - mean)/(k DeltaH)` of the task text by the constant offset.
GPU: `cs_apply_coupled` is a separate entry point with its own bind group layout (post bindings 0-7 plus the state buffer at 9: 7 storage buffers, under the limit of 8); `cs_apply` and its layout are untouched, so the default path is bit-identical (tracer-gpu and moisture-toggle pages unchanged; coupled GPU vs CPU max diff 1.5e-6 on q ~ 0.5 with 600 cells in the clamp range).

### Observed behaviour
equinox jets (map, wind speed): clear two bands, 15 m/s at day 10, saturating at gain 7 by day 90. Solstice day 60: one bright winter jet. Tidally locked with the 5000 m / 10-day defaults: day-night h contrast almost invisible (equator day 108 m vs night 103 m at day 30, max wind 10.6 m/s; the layer is in weak-temperature-gradient balance), hence the 1000 m / DeltaH 600 / tau_rad 1 d / tau_drag 5 d preset (equator +109 m vs 0, h' -150..+265, winds 41 m/s, steady by day 10). Coupled moisture at the solstice follows the summer hemisphere; the static profile stays equatorial.
