export interface HistoryEntry {
  gesture: string;
  confidence: number;
  timestamp: string;
}

interface PredictionHistoryProps {
  history: HistoryEntry[];
}

export default function PredictionHistory({ history }: PredictionHistoryProps) {
  return (
    <div className="bg-signvox-panel rounded-xl border border-slate-700 p-4 w-full max-w-2xl">
      <p className="text-sm uppercase tracking-wide text-slate-400 mb-3">
        Prediction History
      </p>
      {history.length === 0 ? (
        <p className="text-slate-500 text-sm">No predictions yet.</p>
      ) : (
        <ul className="space-y-2 max-h-56 overflow-y-auto">
          {history.map((entry, idx) => (
            <li
              key={`${entry.timestamp}-${idx}`}
              className="flex items-center justify-between text-sm bg-slate-800/60 rounded-lg px-3 py-2"
            >
              <span className="font-medium">{entry.gesture}</span>
              <span className="text-slate-400">{Math.round(entry.confidence * 100)}%</span>
              <span className="text-slate-500 text-xs">{entry.timestamp}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
