import { NextResponse, type NextRequest } from "next/server";

// Content-Security-Policy with a fresh nonce per request, plus the other browser security headers.
// Next.js reads the nonce from the request's CSP header and puts it on its own scripts, so only
// scripts this app serves can run. That needs per-request rendering (see `dynamic` in app/layout.tsx).
//
// The browser talks to the API (NEXT_PUBLIC_API_URL) and, with S3 storage, uploads to and plays
// video from the object store (NEXT_PUBLIC_MEDIA_ORIGINS, comma-separated). Both are build-time values.

const origin = (url: string) => { try { return new URL(url).origin; } catch { return ""; } };
const API_ORIGIN = origin(process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000");
const MEDIA_ORIGINS = (process.env.NEXT_PUBLIC_MEDIA_ORIGINS ?? "").split(",").map((o) => origin(o.trim())).filter(Boolean);
const DEV = process.env.NODE_ENV !== "production";

function policy(nonce: string): string {
  const remote = [API_ORIGIN, ...MEDIA_ORIGINS].filter(Boolean).join(" ");
  return [
    "default-src 'self'",
    // 'unsafe-eval' only in development, where React's debugging tools need it.
    `script-src 'self' 'nonce-${nonce}' 'strict-dynamic'${DEV ? " 'unsafe-eval'" : ""}`,
    // Inline style attributes are used for chart geometry; styles cannot run code.
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self'",
    `connect-src 'self' ${remote}${DEV ? " ws: wss:" : ""}`,
    `media-src 'self' blob: ${remote}`,
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
  ].join("; ");
}

export function middleware(request: NextRequest) {
  const nonce = btoa(crypto.randomUUID());
  const csp = policy(nonce);
  const requestHeaders = new Headers(request.headers);
  requestHeaders.set("x-nonce", nonce);
  requestHeaders.set("Content-Security-Policy", csp);
  const response = NextResponse.next({ request: { headers: requestHeaders } });
  response.headers.set("Content-Security-Policy", csp);
  response.headers.set("X-Frame-Options", "DENY");
  response.headers.set("X-Content-Type-Options", "nosniff");
  response.headers.set("Referrer-Policy", "strict-origin-when-cross-origin");
  response.headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()");
  if (!DEV) response.headers.set("Strict-Transport-Security", "max-age=31536000; includeSubDomains");
  return response;
}

export const config = {
  matcher: [
    {
      source: "/((?!_next/static|_next/image|favicon.ico).*)",
      missing: [{ type: "header", key: "next-router-prefetch" }, { type: "header", key: "purpose", value: "prefetch" }],
    },
  ],
};
