import { createFlatGeometry } from './flat.js';

// Geometry registry: id -> factory(device) returning a geometry object.
export const geometries = {
  flat: createFlatGeometry,
};
