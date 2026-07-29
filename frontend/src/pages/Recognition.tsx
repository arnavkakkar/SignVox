import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import WebcamFeed from "../components/WebcamFeed";
import PredictionDisplay from "../components/PredictionDisplay";
import PredictionHistory, { type HistoryEntry } from "../components/PredictionHistory";
import StatusIndicator from "../components/StatusIndicator";
import { useHandLandmarks } from "../hooks/useHandLandmarks";
import { useSpeech } from "../hooks/useSpeech";
import { checkHealth, predictGesture } from "../services/api";
import { landmarksToFeatureVector, type Landmark } from "../utils/featureVector";

const PREDICTION_INTERVAL_MS = 700;
const MAX_HISTORY = 20;

export default function Recognition() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const latestLandmarksRef = useRef<Landmark[] | null>(null);

  const [gesture, setGesture] = useState<string | null>(null);
  const [confidence, setConfidence] = useState<number | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [backendConnected, setBackendConnected] = useState(false);
  const lastSpokenRef = useRef<string | null>(null);

  const { speak, speakAgain } = useSpeech();

  const handleLandmarks = useCallback((landmarks: Landmark[]) => {
    latestLandmarksRef.current = landmarks;
  }, []);

  const { status, errorMessage } = useHandLandmarks({
    videoRef,
    canvasRef,
    onLandmarks: handleLandmarks,
    enabled: true,
  });

  // Poll backend health once, and again if it was unreachable.
  useEffect(() => {
    let cancelled = false;
    async function poll() {
      const ok = await checkHealth();
      if (!cancelled) setBackendConnected(ok);
    }
    poll();
    const id = setInterval(poll, 5000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  // Periodically send the latest landmarks to the backend for prediction.
  useEffect(() => {
    const id = setInterval(async () => {
      const landmarks = latestLandmarksRef.current;
      if (!landmarks) return;

      try {
        const features = landmarksToFeatureVector(landmarks);
        const result = await predictGesture(features);
        setGesture(result.gesture);
        setConfidence(result.confidence);

        setHistory((prev) => {
          const entry: HistoryEntry = {
            gesture: result.gesture,
            confidence: result.confidence,
            timestamp: new Date().toLocaleTimeString(),
          };
          return [entry, ...prev].slice(0, MAX_HISTORY);
        });

        if (result.gesture !== lastSpokenRef.current && result.confidence > 0.6) {
          speak(result.gesture);
          lastSpokenRef.current = result.gesture;
        }
      } catch (err) {
        console.error("Prediction request failed:", err);
      }
    }, PREDICTION_INTERVAL_MS);

    return () => clearInterval(id);
  }, [speak]);

  return (
    <div className="min-h-screen flex flex-col items-center gap-6 py-10 px-4">
      <div className="w-full max-w-2xl flex items-center justify-between">
        <Link to="/" className="text-slate-400 hover:text-slate-200 text-sm">
          ← Back to Home
        </Link>
        <h1 className="text-xl font-bold">
          <span className="text-signvox-accent">Sign</span>
          <span className="text-signvox-accent2">Vox</span> Recognition
        </h1>
      </div>

      <WebcamFeed videoRef={videoRef} canvasRef={canvasRef} />

      <StatusIndicator
        status={status}
        errorMessage={errorMessage}
        backendConnected={backendConnected}
      />

      <PredictionDisplay
        gesture={gesture}
        confidence={confidence}
        onSpeakAgain={speakAgain}
      />

      <PredictionHistory history={history} />
    </div>
  );
}
