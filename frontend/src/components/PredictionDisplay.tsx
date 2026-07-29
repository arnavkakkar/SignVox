interface PredictionDisplayProps {
  gesture: string | null;
  confidence: number | null;
  onSpeakAgain: () => void;
}

export default function PredictionDisplay({
  gesture,
  confidence,
  onSpeakAgain,
}: PredictionDisplayProps) {
  const confidencePercent = confidence !== null ? Math.round(confidence * 100) : 0;

  return (
    <div className="bg-signvox-panel rounded-xl border border-slate-700 p-6 w-full max-w-2xl">
      <p className="text-sm uppercase tracking-wide text-slate-400 mb-1">
        Current Prediction
      </p>
      <div className="flex items-center justify-between">
        <h2 className="text-4xl font-bold text-signvox-accent">
          {gesture ?? "—"}
        </h2>
        <button
          onClick={onSpeakAgain}
          disabled={!gesture}
          className="px-4 py-2 rounded-lg bg-signvox-accent2 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed transition-colors text-sm font-medium"
        >
          🔊 Speak Again
        </button>
      </div>

      <div className="mt-4">
        <div className="flex justify-between text-xs text-slate-400 mb-1">
          <span>Confidence</span>
          <span>{confidencePercent}%</span>
        </div>
        <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
          <div
            className="h-full bg-signvox-accent transition-all duration-300"
            style={{ width: `${confidencePercent}%` }}
          />
        </div>
      </div>
    </div>
  );
}
