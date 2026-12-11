// ATLAS Application Theme Configuration
// Defines the institutional color palette and design tokens

export const theme = {
  colors: {
    // Midnight navy foundation
    navy: {
      900: "#0a0e17",
      800: "#121826",
      700: "#1a2233",
      600: "#242e42",
      500: "#344055",
    },
    // Electric blue and cyan accents
    electric: {
      blue: "#00d4ff",
      cyan: "#00f2ff",
    },
    // Emerald for positive states
    emerald: {
      400: "#34d399",
      500: "#10b981",
      600: "#059669",
    },
    // Restrained red for negative states
    red: {
      500: "#ef4444",
      100: "#fecaca",
    },
  },
  spacing: {
    xs: "0.5rem",
    sm: "0.75rem",
    md: "1rem",
    lg: "1.5rem",
    xl: "2rem",
    "2xl": "3rem",
  },
  borderRadius: {
    sm: "0.375rem",
    md: "0.5rem",
    lg: "0.75rem",
    xl: "1rem",
  },
  transitions: {
    fast: "150ms ease-out",
    normal: "250ms ease-out",
    slow: "350ms ease-out",
  },
} as const;

export type Theme = typeof theme;
