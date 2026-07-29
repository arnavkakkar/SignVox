/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        signvox: {
          bg: "#0b1120",
          panel: "#111827",
          accent: "#22d3ee",
          accent2: "#6366f1",
        },
      },
    },
  },
  plugins: [],
};
