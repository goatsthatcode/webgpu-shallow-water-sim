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
