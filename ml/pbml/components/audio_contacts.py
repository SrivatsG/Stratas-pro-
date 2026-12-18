"""Rallies and shot times from paddle sounds: an untrained stand-in until the rally and contact models are trained.

A paddle hitting the ball makes a short, sharp "pop" across the high frequencies. This finds sharp
sounds clearly louder than the background around them, removes the server's bounces before the
serve and the ball's bounce just before a hit, and groups what is left into rallies.

Checked on one rooftop recording (GP020273, Dec 2026) by looking at frames at each detection:
every shot seen had a sound; roughly a quarter to a third of the detected sounds were ball bounces;
soft dinks are often too quiet; a stretch of play with no shots was silent. No measured precision or
recall yet. Everything it finds goes to the dashboard as a candidate a person checks.

Known limits: neighbouring courts, loud talk and paddle taps between points also make sounds; the
camera's microphone hears the near side better than the far side.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

VERSION = "audio-onset-0.1"
DEFAULTS = {
    "band_hz": (3000, 16000),
    "min_db": 22.0,             # dB above the local background (20th percentile over 2 s)
    "min_gap_s": 0.15,          # two sounds closer than this are one
    "bounce_before_hit_s": 0.35, # a quieter sound this soon before a louder one: the ball bouncing before the hit
    "rally_gap_s": 5.0,         # quiet longer than this ends a rally (soft dinks are often silent)
    "serve_bounce_gap_s": 0.6,  # sounds this close together at a rally's start: the server bouncing the ball
    "min_hits": 2,              # a serve and at least a return
    "lead_s": 0.5, "tail_s": 1.0,
}


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Mono float32 samples and the sample rate of a video's first audio track."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("the video has no audio track")
        stream = container.streams.audio[0]
        rate = stream.rate
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        chunks = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("the audio track is empty")
    return np.concatenate(chunks).astype(np.float32), int(rate)


def find_sounds(x: np.ndarray, rate: int, params: dict | None = None) -> list[dict]:
    """Sharp sounds: [{"t": seconds, "db": dB above the background}], time ascending."""
    from scipy import ndimage, signal

    p = {**DEFAULTS, **(params or {})}
    nper, hop = 512, 128
    f, t, z = signal.stft(x, fs=rate, nperseg=nper, noverlap=nper - hop, boundary=None, padded=False)
    band = (f >= p["band_hz"][0]) & (f <= p["band_hz"][1])
    if not band.any() or z.shape[1] < 3:
        return []
    level = 10 * np.log10((np.abs(z[band]) ** 2).sum(axis=0) + 1e-9)
    fps = rate / hop
    background = ndimage.percentile_filter(level, 20, size=max(3, int(2.0 * fps)), mode="nearest")
    above = level - background
    peaks, _ = signal.find_peaks(above, height=p["min_db"], distance=max(1, int(p["min_gap_s"] * fps)))
    return [{"t": float(t[i]), "db": float(above[i])} for i in peaks]


def group_rallies(sounds: list[dict], params: dict | None = None) -> tuple[list[dict], dict]:
    """Rallies [{"start_s", "end_s", "hits": [{"t", "db"}]}] and counts of what was dropped."""
    p = {**DEFAULTS, **(params or {})}
    s = sounds
    keep = [x for i, x in enumerate(s)
            if not (i + 1 < len(s) and s[i + 1]["t"] - x["t"] <= p["bounce_before_hit_s"] and s[i + 1]["db"] > x["db"])]
    stats = {"sounds": len(s), "bounce_before_hit": len(s) - len(keep), "serve_bounces": 0, "lone": 0}
    groups, cur = [], []
    for x in keep:
        if cur and x["t"] - cur[-1]["t"] > p["rally_gap_s"]:
            groups.append(cur)
            cur = []
        cur.append(x)
    if cur:
        groups.append(cur)
    rallies = []
    for g in groups:
        i = 0
        while i + 1 < len(g) and g[i + 1]["t"] - g[i]["t"] < p["serve_bounce_gap_s"]:
            i += 1
        if i > 0:
            stats["serve_bounces"] += i + 1
            g = g[i + 1:]
        if len(g) < p["min_hits"]:
            stats["lone"] += len(g)
            continue
        rallies.append({"start_s": max(0.0, g[0]["t"] - p["lead_s"]), "end_s": g[-1]["t"] + p["tail_s"], "hits": g})
    return rallies, stats


def detect(video_path: Path, params: dict | None = None) -> tuple[list[dict], list[dict], dict]:
    """(rallies, events, info) in the inference result format. All candidates; confidence stays under review level."""
    x, rate = load_audio(video_path)
    sounds = find_sounds(x, rate, params)
    groups, stats = group_rallies(sounds, params)
    rallies, events = [], []
    for g in groups:
        rallies.append({"start_ms": int(round(g["start_s"] * 1000)), "end_ms": int(round(g["end_s"] * 1000)),
                        "confidence": 0.4, "model_version": VERSION})
        for h in g["hits"]:
            events.append({"timestamp_ms": int(round(h["t"] * 1000)), "shot_class": "unknown", "actor_track_id": None,
                           # louder sounds are a little more likely to be hits; every one still needs a look
                           "confidence": round(min(0.6, 0.2 + h["db"] / 100), 2), "image_xy": None, "court_xy_m": None,
                           "model_version": VERSION})
    info = {**stats, "rallies": len(rallies), "hits": len(events), "seconds_of_audio": round(len(x) / rate, 1)}
    return rallies, events, info
