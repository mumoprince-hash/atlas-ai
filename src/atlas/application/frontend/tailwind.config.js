/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#070b12',
          900: '#0b101a',
          800: '#121a28',
          700: '#1a2536',
          600: '#26344a',
          500: '#344764',
        },
        electric: {
          blue: '#2dd4ff',
          cyan: '#67e8f9',
          deep: '#3b82f6',
        },
        emerald: { 400: '#34d399', 500: '#10b981', 600: '#059669' },
        red: { 400: '#f87171', 500: '#ef4444', 600: '#dc2626' },
        amber: { 400: '#fbbf24', 500: '#f59e0b' },
        slate: {
          950: '#0a0f19', 900: '#111827', 800: '#1f2937', 700: '#334155',
          600: '#475569', 500: '#64748b', 400: '#93a4bc', 300: '#c7d5e6', 200: '#e2e8f0',
        },
        foreground: '#eef4fb',
        'muted-foreground': '#93a4bc',
        border: 'rgba(148,163,184,0.12)',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'monospace'],
      },
      boxShadow: {
        panel: '0 1px 0 rgba(255,255,255,0.03) inset, 0 8px 24px rgba(0,0,0,0.22)',
        glow: '0 0 0 1px rgba(45,212,255,0.12), 0 8px 30px rgba(45,212,255,0.08)',
      },
      backgroundImage: {
        'grid-fade': 'radial-gradient(circle at center, transparent 0%, #0b101a 100%)',
      },
    },
  },
  plugins: [],
}
