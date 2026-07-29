import { forwardRef } from "react";

interface WebcamFeedProps {
  videoRef: React.RefObject<HTMLVideoElement>;
  canvasRef: React.RefObject<HTMLCanvasElement>;
}

/**
 * Renders the raw <video> element (hidden) plus the <canvas> overlay
 * that useHandLandmarks draws the skeleton onto. The canvas is what's
 * actually visible to the user, mirrored so it feels like a mirror.
 */
const WebcamFeed = forwardRef<HTMLDivElement, WebcamFeedProps>(
  ({ videoRef, canvasRef }, ref) => {
    return (
      <div
        ref={ref}
        className="relative w-full max-w-2xl aspect-video bg-black rounded-xl overflow-hidden border border-slate-700 shadow-lg"
      >
        <video
          ref={videoRef}
          className="absolute inset-0 w-full h-full object-cover -scale-x-100 opacity-0"
          muted
          playsInline
        />
        <canvas
          ref={canvasRef}
          className="absolute inset-0 w-full h-full -scale-x-100"
        />
      </div>
    );
  }
);

WebcamFeed.displayName = "WebcamFeed";

export default WebcamFeed;
