import { useCallback, useRef } from "react";

/**
 * Small wrapper around the browser's SpeechSynthesis API.
 * Keeps track of the last spoken text so "Speak Again" can replay it
 * without needing the caller to pass it back in.
 */
export function useSpeech() {
  const lastTextRef = useRef<string>("");

  const speak = useCallback((text: string) => {
    if (!text) return;
    if (!("speechSynthesis" in window)) {
      console.warn("SpeechSynthesis is not supported in this browser.");
      return;
    }

    lastTextRef.current = text;

    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 0.95;
    utterance.pitch = 1;
    window.speechSynthesis.speak(utterance);
  }, []);

  const speakAgain = useCallback(() => {
    if (lastTextRef.current) {
      speak(lastTextRef.current);
    }
  }, [speak]);

  return { speak, speakAgain };
}
