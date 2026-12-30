// Nonlinear balance for the spherical shallow-water model (T11a). Plain JS, float64, runs under node
// and in the browser (used by src/geometries/sphere-ic.js to build balanced initial conditions).
//
// The model's divergence equation (src/spectral/swe-sphere-cpu.js, swe-sphere.wgsl) is
//     d delta/dt = curl(eta V) - lap(Phi' + Phi_s + KE),   eta = zeta + f,  KE = |V|^2 / 2.
// Setting delta = 0 AND d delta/dt = 0 gives the nonlinear balance equation
//     lap(Phi + Phi_s + KE) = curl(eta V)
// so the free-surface geopotential g h = Phi + Phi_s (Phi = g x fluid depth) is
//     g h = lap^-1[ curl(eta V) ] - KE + const,
// computed with the model's own (dealiased, T-truncated) transforms. The constant is chosen so the
// area-mean FLUID DEPTH (h - h_s) equals meanDepth. lap^-1 drops l = 0, so only the constant is free.
// For a steady zonal flow (e.g. Williamson case 2) this is exactly the gradient-wind balance
// g dh/dphi = -a u (f + u tan(phi)/a); for an unsteady flow it removes the initial divergence
// tendency (no fast gravity-wave adjustment at t = 0), see tests/sphere-demos.test.mjs.
//
// balancedHeight(sht, { zeta | u, v, f, meanDepth, hs, g })
//   sht        createSHTCPU (or the fast variant) with the planet radius a
//   zeta       spectral relative vorticity (triangular layout), OR grid winds u, v (m/s; the
//              divergent part is discarded: the balanced wind is the rotational part of V)
//   f          Coriolis grid (1/s, row-major; may be rotated)
//   meanDepth  requested area-mean fluid depth (m)
//   hs         optional topography grid (m)
// returns { h, u, v, zeta, psi }: h = balanced free-surface height grid (T-truncated), u, v = the
//   non-divergent, T-truncated winds the balance was computed from (write these into the IC so the
//   model starts from exactly the balanced pair), zeta / psi spectra.
export function balancedHeight(sht, { zeta, u, v, f, meanDepth, hs = null, g = 9.80616 }) {
  const ng = sht.gridSize, nsf = sht.specFloats;
  if (!zeta) {
    if (!u || !v) throw new Error('balancedHeight: need zeta (spectral) or grid u, v');
    zeta = sht.analysisDivCurl(u, v).curl;
  }
  const psi = sht.invLaplacian(zeta);
  const vel = sht.synthesisUV(psi, new Float64Array(nsf));
  const zg = sht.synthesis(zeta);
  const etaU = new Float64Array(ng), etaV = new Float64Array(ng), ke = new Float64Array(ng);
  for (let k = 0; k < ng; k++) {
    const eta = zg[k] + f[k];
    etaU[k] = eta * vel.u[k]; etaV[k] = eta * vel.v[k];
    ke[k] = 0.5 * (vel.u[k] * vel.u[k] + vel.v[k] * vel.v[k]);
  }
  const rhs = sht.invLaplacian(sht.analysisDivCurl(etaU, etaV).curl);
  const keSpec = sht.analysis(ke);
  const phisSpec = hs ? sht.analysis(Float64Array.from(hs, (x) => g * x)) : new Float64Array(nsf);
  // Phi' (depth geopotential minus its mean) = lap^-1 curl(eta V) - KE - Phi_s, mean removed
  const phi = new Float64Array(nsf);
  for (let i = 0; i < nsf; i++) phi[i] = rhs[i] - keSpec[i] - phisSpec[i];
  phi[0] = 0; phi[1] = 0;
  const pg = sht.synthesis(phi), psg = hs ? sht.synthesis(phisSpec) : null;
  const h = new Float64Array(ng);
  for (let k = 0; k < ng; k++) h[k] = meanDepth + (pg[k] + (psg ? psg[k] : 0)) / g;
  return { h, u: vel.u, v: vel.v, zeta, psi };
}
