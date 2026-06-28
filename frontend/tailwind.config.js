/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          DEFAULT: "#0f1419",
          soft: "#151b24",
          mute: "#6b7280",
        },
        accent: {
          DEFAULT: "#5eead4",
          dim: "#2dd4bf",
        },
        alert: "#fb7185",
      },
      fontFamily: {
        sans: ["IBM Plex Sans", "system-ui", "sans-serif"],
        mono: ["IBM Plex Mono", "ui-monospace", "monospace"],
      },
      boxShadow: {
        glow: "0 0 40px rgba(94, 234, 212, 0.12)",
      },
    },
  },
  plugins: [],
};
