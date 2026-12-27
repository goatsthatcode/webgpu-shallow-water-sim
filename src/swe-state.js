// Shared SWE state: two ping-pong buffers in [h1 | u1 | v1 | h2 | u2 | v2] layout.
// Initial condition is geometry-specific, supplied by the geometry as makeIC(sigma).
export function createSweState(device, geometry, makeIC) {
  const cellCount  = geometry.nx * geometry.ny;
  const fieldBytes = cellCount * 6 * 4;

  const bufs = [0, 1].map(i => device.createBuffer({
    label: `state-${i}`, size: fieldBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  }));

  return {
    bufs, cellCount, fieldBytes,
    uploadIC(sigma) {
      device.queue.writeBuffer(bufs[0], 0, makeIC(sigma));
      device.queue.writeBuffer(bufs[1], 0, new Float32Array(cellCount * 6));
    },
    destroy() { bufs.forEach(b => b.destroy()); },
  };
}
