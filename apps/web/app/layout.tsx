import type { Metadata } from "next";
import { Archivo, DM_Mono, Instrument_Serif } from "next/font/google";
import "./globals.css";

// One grotesque at two widths (text at 100, display at 125) + a serif italic for commentary + mono for data.
const sans = Archivo({ subsets: ["latin"], axes: ["wdth"], variable: "--font-sans" });
const serif = Instrument_Serif({ subsets: ["latin"], weight: "400", style: ["italic", "normal"], variable: "--font-serif" });
const mono = DM_Mono({ subsets: ["latin"], weight: ["400", "500"], variable: "--font-mono" });

// Render per request so each page carries the CSP nonce set in middleware.ts.
export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "pickleballIQ",
  description: "Coach-first pickleball match intelligence: tracked rallies, evidence-linked findings, athlete development.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${sans.variable} ${serif.variable} ${mono.variable}`}>
      <body>{children}</body>
    </html>
  );
}
