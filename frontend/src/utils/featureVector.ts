export interface Landmark {
  x: number;
  y: number;
  z: number;
}

/**
 * Flatten 21 MediaPipe (x, y, z) landmarks into a single 63-length
 * array, in the exact order the backend expects.
 *
 * This is the seam between "whatever produced the landmarks" (webcam
 * + MediaPipe today, a sensor glove tomorrow) and the ML model, which
 * only ever consumes this flat vector.
 */
export function landmarksToFeatureVector(landmarks: Landmark[]): number[] {
  const features: number[] = [];
  for (const point of landmarks) {
    features.push(point.x, point.y, point.z);
  }
  return features;
}

export const EXPECTED_LANDMARK_COUNT = 21;
export const EXPECTED_FEATURE_LENGTH = EXPECTED_LANDMARK_COUNT * 3;

export function isValidFeatureVector(vector: number[]): boolean {
  return vector.length === EXPECTED_FEATURE_LENGTH && vector.every((v) => Number.isFinite(v));
}
