/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'sme-dark': '#0f172a',
        'sme-primary': '#3b82f6',
        'sme-accent': '#10b981',
      }
    },
  },
  plugins: [],
}
