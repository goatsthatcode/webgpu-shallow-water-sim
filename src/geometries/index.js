import { createFlatGeometry }   from './flat.js';
import { createSphereGeometry } from './sphere.js';

// Geometry registry: id -> factory(device) returning a geometry object.
export const geometries = {
  flat: createFlatGeometry,
  sphere: createSphereGeometry,
};
