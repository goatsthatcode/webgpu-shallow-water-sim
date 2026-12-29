// Latent-heating source buffers for the flat schemes (T8d, docs/SPEC-T8-tracers.md decision 4).
// The flat LF and RK4 tendency kernels bind (3) the tracer's precipitation-rate buffer and (4) its diag
// buffer (diag[3] = area-weighted mean precipitation, written by tracer-post.wgsl cs_pmean_part/_final). sim.js
// passes tracer.precip / tracer.diag in the scheme ctx; schemes built without them (standalone tests)
// get zero-filled dummies, i.e. no source whatever Params.lambda is.
// Returns { entries: bind-group entries for bindings 3 and 4, destroy() } (destroy frees only dummies).
export function latentSourceBuffers(device, cells, precip, diag) {
  const own = [];
  const dummy = (label, bytes) => {
    const b = device.createBuffer({ label, size: bytes, usage: GPUBufferUsage.STORAGE });
    own.push(b);
    return b;
  };
  const p = precip ?? dummy('latent-precip-dummy', cells * 4);
  const d = diag ?? dummy('latent-diag-dummy', 16);
  return {
    entries: [
      { binding: 3, resource: { buffer: p } },
      { binding: 4, resource: { buffer: d } },
    ],
    destroy() { own.forEach(b => b.destroy()); },
  };
}
