import type { Metadata } from "next";
import { Archivo, DM_Mono, Exo_2, Instrument_Serif } from "next/font/google";
import "./globals.css";

// One grotesque at two widths (text at 100, display at 125) + a serif italic for commentary + mono for data.
const sans = Archivo({ subsets: ["latin"], axes: ["wdth"], variable: "--font-sans" });
const serif = Instrument_Serif({ subsets: ["latin"], weight: "400", style: ["italic", "normal"], variable: "--font-serif" });
const mono = DM_Mono({ subsets: ["latin"], weight: ["400", "500"], variable: "--font-mono" });
// The slanted capitals of the Stratas logo: wordmark everywhere, headings on the landing page.
const brand = Exo_2({ subsets: ["latin"], style: "italic", variable: "--font-brand" });

// Render per request so each page carries the CSP nonce set in middleware.ts.
export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "Stratas Pro",
  description: "Coach-first pickleball match intelligence: tracked rallies, evidence-linked findings, athlete development.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${sans.variable} ${serif.variable} ${mono.variable} ${brand.variable}`}>
      <body>{children}</body>
    </html>
  );
}
