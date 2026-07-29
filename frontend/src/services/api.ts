import axios from "axios";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 5000,
  headers: { "Content-Type": "application/json" },
});

export interface PredictResponse {
  gesture: string;
  confidence: number;
}

export interface TrainResponse {
  best_model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  confusion_matrix: number[][];
  labels: string[];
  all_results: Record<string, unknown>;
}

/**
 * Send a flattened 63-value landmark feature vector to the backend
 * and get back the predicted gesture + confidence.
 *
 * This is the ONLY function that needs to change if the input source
 * ever moves from webcam+MediaPipe landmarks to sensor-glove readings —
 * both just need to be flattened into a 63-length number[].
 */
export async function predictGesture(features: number[]): Promise<PredictResponse> {
  const { data } = await apiClient.post<PredictResponse>("/predict", { features });
  return data;
}

export async function trainModel(options?: {
  datasetPath?: string;
  modelType?: "random_forest" | "svm" | "knn";
  testSize?: number;
}): Promise<TrainResponse> {
  const { data } = await apiClient.post<TrainResponse>("/train", {
    dataset_path: options?.datasetPath,
    model_type: options?.modelType,
    test_size: options?.testSize ?? 0.2,
  });
  return data;
}

export async function saveModel(filename?: string): Promise<void> {
  await apiClient.post("/save-model", { filename });
}

export async function loadModel(filename?: string): Promise<void> {
  await apiClient.post("/load-model", { filename });
}

export async function checkHealth(): Promise<boolean> {
  try {
    await apiClient.get("/");
    return true;
  } catch {
    return false;
  }
}
