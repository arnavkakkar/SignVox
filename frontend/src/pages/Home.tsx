import { useNavigate } from "react-router-dom";

export default function Home() {
  const navigate = useNavigate();

  return (
    <div className="min-h-screen flex flex-col items-center justify-center text-center px-6">
      <div className="mb-8">
        <h1 className="text-5xl md:text-6xl font-extrabold tracking-tight">
          <span className="text-signvox-accent">Sign</span>
          <span className="text-signvox-accent2">Vox</span>
        </h1>
        <p className="mt-4 text-lg text-slate-400 max-w-xl mx-auto">
          Real-time Indian Sign Language recognition — turning hand gestures
          into text and speech, right in your browser.
        </p>
      </div>

      <button
        onClick={() => navigate("/recognize")}
        className="px-8 py-3 rounded-xl bg-signvox-accent2 hover:bg-indigo-500 transition-colors text-lg font-semibold shadow-lg shadow-indigo-900/40"
      >
        Start Recognition
      </button>

      <p className="mt-6 text-xs text-slate-500 max-w-md">
        Requires webcam access. Built to swap in a sensor glove later without
        changing the recognition model.
      </p>
    </div>
  );
}
