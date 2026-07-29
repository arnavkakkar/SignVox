import type { CameraStatus } from "../hooks/useHandLandmarks";

interface StatusIndicatorProps {
  status: CameraStatus;
  errorMessage: string | null;
  backendConnected: boolean;
}

const STATUS_CONFIG: Record<CameraStatus, { label: string; color: string }> = {
  idle: { label: "Idle", color: "bg-slate-500" },
  loading: { label: "Starting camera…", color: "bg-yellow-500" },
  ready: { label: "Hand detected", color: "bg-green-500" },
  "no-hand": { label: "No hand detected", color: "bg-orange-500" },
  error: { label: "Camera error", color: "bg-red-500" },
};

export default function StatusIndicator({
  status,
  errorMessage,
  backendConnected,
}: StatusIndicatorProps) {
  const config = STATUS_CONFIG[status];

  return (
    <div className="flex flex-col gap-1 w-full max-w-2xl">
      <div className="flex items-center gap-4 text-sm">
        <div className="flex items-center gap-2">
          <span className={`w-2.5 h-2.5 rounded-full ${config.color}`} />
          <span>{config.label}</span>
        </div>
        <div className="flex items-center gap-2">
          <span
            className={`w-2.5 h-2.5 rounded-full ${
              backendConnected ? "bg-green-500" : "bg-red-500"
            }`}
          />
          <span>{backendConnected ? "Backend connected" : "Backend unreachable"}</span>
        </div>
      </div>
      {errorMessage && (
        <p className="text-red-400 text-xs">{errorMessage}</p>
      )}
    </div>
  );
}
