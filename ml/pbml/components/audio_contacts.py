"""Rallies and shot times from paddle sounds: an untrained stand-in until the rally and contact models are trained.

A paddle hitting the ball makes a short, sharp "pop" across the high frequencies. This finds sharp
sounds clearly louder than the background around them, removes the server's bounces before the
serve and the ball's bounce just before a hit, and groups what is left into rallies.

Rally ends: soft dinks at the kitchen are often too quiet to hear, so the last loud hit is often
1-4 s before the point really ends. With calibrated player tracks, the end is pushed on while play
still looks live: jerky movement, players closer to the net, and a steady patter of quieter sounds
(two of the three). Measured on one match (GP020273, Dec 2026) against 13 ends read from the frames:
mean end error 1.1 s -> 0.9 s, ends more than 0.75 s early 8 -> 1, ends more than 1.5 s late 0 -> 2;
of 5 ends that were clearly cut short, 3 now reach the real end. Tuned and measured on the same
match, so treat these numbers as optimistic.

Since 0.4, in doubles with calibrated tracks, the breaks between points come from the players as well
(`point_resets`): sounds while somebody waits for the next serve are left out, so points no longer run
together where other courts keep making noise. On one tournament clip (237 s, 8 rallies read from the
frames) 6 of 8 rallies were found with 4 extra, where sound alone found none of them and merged most.

What it cannot do: tell two points apart when nobody is seen walking back to the baseline, find a rally
of two or three hits inside a longer break, or join a point that a long quiet dink exchange split in
two. Rallies with a long silence inside are tagged so a person checks them for two points; on GP020273
this caught all 3 merged points, with 6 false alarms (before 0.4). Rallies touching the start or end of the file are tagged too: a camera that splits recordings into files cuts points
in half.

Bounces inside a rally are told from hits by their sound: a paddle hit is louder, starts more sharply and has
more low "thock" (0.6-2 kHz) under the click. The score was fitted on 197 hits and 65 deleted sounds
of GP020273. On rallies left out of the fit, about a third of the false sounds go and about 5 % of
the real hits go with them, so bounces still get through and every shot still needs a look.

Known limits: neighbouring courts, loud talk and paddle taps between points also make sounds; the
camera's microphone hears the near side better than the far side. No measured precision or recall
for shots yet. Everything it finds goes to the dashboard as a candidate a person checks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import point_resets

VERSION = "audio-onset-0.4"
NET_Y_M = 13.4112 / 2
DEFAULTS = {
    "band_hz": (3000, 16000),
    "min_db": 22.0,             # dB above the local background (20th percentile over 2 s)
    "quiet_db": 12.0,           # quieter sounds still count towards "play sounds busy"
    "min_gap_s": 0.15,          # two sounds closer than this are one
    "bounce_before_hit_s": 0.35, # a quieter sound this soon before a louder one: the ball bouncing before the hit
    "rally_gap_s": 5.0,         # quiet longer than this ends a rally (soft dinks are often silent)
    "serve_bounce_gap_s": 0.6,  # sounds this close together at a rally's start: the server bouncing the ball
    # hit or bounce, by sound: logistic score over (db, rise_db, body_db)
    "hit_weights": (0.1088, 0.0473, 0.0628),
    "hit_bias": -4.584,
    "min_hit_score": 0.261,      # sounds inside a rally scoring lower are ball bounces; 0 keeps everything
    "min_hits": 2,              # a serve and at least a return
    "lead_s": 0.5, "tail_s": 1.0,
    # live play (needs calibrated tracks)
    "live_step_s": 0.1,
    "live_sounds": 4,           # at least this many sounds >= quiet_db within +-1.5 s
    "live_jerk": 0.9,           # mean change of player speed between 0.1 s steps (m/s), averaged over +-1 s
    "live_net_m": 5.2,          # mean player distance from the net (m), averaged over +-1 s
    "live_share": 0.7,          # share of live steps over 1 s needed to keep a rally going
    "extend_max_s": 4.0,        # never past the last hit + this
    "extend_pad_s": 0.5,
    "next_rally_margin_s": 2.0, # never within this of the next rally's first hit
    "check_gap_s": 3.5,         # a silence this long inside a rally: tag it to be checked for two points
    "reset_slack_s": 0.5,       # hits this close to either end of a break between points still count
    "serve_seen_s": 3.0,        # a serve seen in the movement this long before the first hit starts the rally
    "edge_s": 1.5,              # a rally this close to the start or end of the file: tag it as cut off
}
TAG_TWO_POINTS = "check: maybe two points"
TAG_CUT_START = "cut off: started before the video"
TAG_CUT_END = "cut off: goes past the video"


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
    """Sharp sounds, time ascending: [{"t": seconds, "db": dB above the background, "rise_db": how much
    louder than 12 ms before, "body_db": low (0.6-2 kHz) against high (3 kHz up) energy}]."""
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
    power = np.abs(z) ** 2
    low, high = power[(f >= 600) & (f < 2000)].sum(axis=0), power[f >= 3000].sum(axis=0)
    before = int(0.012 * fps)
    out = []
    for i in peaks:
        around = slice(max(0, i - 3), i + 8)
        body = 10 * np.log10((low[around].sum() + 1e-12) / (high[around].sum() + 1e-12))
        out.append({"t": float(t[i]), "db": float(above[i]), "rise_db": float(level[i] - level[max(0, i - before)]),
                    "body_db": float(body)})
    return out


def hit_score(sound: dict, params: dict | None = None) -> float | None:
    """0..1, higher for a paddle hit and lower for a ball bounce; None when the sound was not described."""
    p = {**DEFAULTS, **(params or {})}
    if "rise_db" not in sound or "body_db" not in sound:
        return None
    a, b, c = p["hit_weights"]
    return float(1 / (1 + np.exp(-(a * sound["db"] + b * sound["rise_db"] + c * sound["body_db"] + p["hit_bias"]))))


def drop_bounces(rallies: list[dict], params: dict | None = None) -> int:
    """Remove the sounds that are more like a bounce from each rally's hits; returns how many went.

    Rally times stay as they are, and a rally never falls below `min_hits`: its best-scoring sounds stay."""
    p = {**DEFAULTS, **(params or {})}
    dropped = 0
    for rally in rallies:
        scored = [(1.0 if (v := hit_score(h, p)) is None else v, k) for k, h in enumerate(rally["hits"])]
        best = {k for _, k in sorted(scored, reverse=True)[:p["min_hits"]]}
        keep = [h for (v, k), h in zip(scored, rally["hits"]) if v >= p["min_hit_score"] or k in best]
        dropped += len(rally["hits"]) - len(keep)
        rally["hits"] = keep
    return dropped


def _window_mean(x: np.ndarray, half: int) -> np.ndarray:
    """Mean over +-half steps, ignoring gaps (NaN where the whole window is empty)."""
    ok = np.isfinite(x)
    kernel = np.ones(2 * half + 1)
    total = np.convolve(np.where(ok, x, 0.0), kernel, mode="same")
    count = np.convolve(ok.astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def live_play(sounds: list[dict], tracks: list[dict] | None, duration_s: float, params: dict | None = None) -> np.ndarray | None:
    """Per step (live_step_s): does play look live? None without calibrated tracks.

    `tracks` are inference track records: [{"points": [{"t_ms", "court_xy_m": [x, y] or None}, ...]}].
    """
    p = {**DEFAULTS, **(params or {})}
    step = p["live_step_s"]
    n = int(duration_s / step) + 1
    jerk_sum, dist_sum = np.zeros(n), np.zeros(n)
    jerk_n, dist_n = np.zeros(n), np.zeros(n)
    used = 0
    for track in tracks or []:
        pts = [(q["t_ms"] / 1000.0, q["court_xy_m"]) for q in track.get("points", []) if q.get("court_xy_m") is not None]
        if len(pts) < 3:
            continue
        ts = np.array([t for t, _ in pts])
        xy = np.array([c for _, c in pts], dtype=float)
        on = (np.abs(xy[:, 0]) <= 4.5) & (xy[:, 1] >= -3.0) & (xy[:, 1] <= 16.4)   # on or just around the court
        ts, xy = ts[on], xy[on]
        if len(ts) < 3:
            continue
        used += 1
        # nearest point to each grid step, within 0.15 s
        lo, hi = max(0, int(ts[0] / step)), min(n - 1, int(ts[-1] / step) + 1)
        grid_t = np.arange(lo, hi + 1) * step
        j = np.clip(np.searchsorted(ts, grid_t), 1, len(ts) - 1)
        j = np.where(np.abs(ts[j - 1] - grid_t) <= np.abs(ts[j] - grid_t), j - 1, j)
        near = np.abs(ts[j] - grid_t) <= 0.15
        g = np.where(near[:, None], xy[j], np.nan)
        speed = np.full(len(g), np.nan)
        speed[1:-1] = np.hypot(*(g[2:] - g[:-2]).T) / (2 * step)
        jerk = np.full(len(g), np.nan)
        jerk[1:] = np.abs(np.diff(speed))
        dist = np.abs(g[:, 1] - NET_Y_M)
        for arr, total, count in ((jerk, jerk_sum, jerk_n), (dist, dist_sum, dist_n)):
            ok = np.isfinite(arr)
            total[lo:hi + 1][ok] += arr[ok]
            count[lo:hi + 1][ok] += 1
    if not used:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        jerk = np.where(jerk_n > 0, jerk_sum / np.maximum(jerk_n, 1), np.nan)
        dist = np.where(dist_n > 0, dist_sum / np.maximum(dist_n, 1), np.nan)
    second = int(round(1.0 / step))
    jerk, dist = _window_mean(jerk, second), _window_mean(dist, second)
    hits = np.zeros(n)
    for s in sounds:
        if s["db"] >= p["quiet_db"]:
            hits[min(n - 1, int(round(s["t"] / step)))] += 1
    busy = np.convolve(hits, np.ones(2 * int(round(1.5 / step)) + 1), mode="same")
    votes = ((busy >= p["live_sounds"]).astype(int) + np.nan_to_num(jerk >= p["live_jerk"]).astype(int)
             + np.nan_to_num(dist <= p["live_net_m"]).astype(int))
    live = (votes >= 2).astype(float)
    return np.convolve(live, np.ones(second + 1) / (second + 1), mode="same") >= p["live_share"]


def group_rallies(sounds: list[dict], params: dict | None = None, live: np.ndarray | None = None,
                  duration_s: float | None = None, resets: list[dict] | None = None) -> tuple[list[dict], dict]:
    """Rallies [{"start_s", "end_s", "hits": [{"t", "db"}], "tags": [...]}] and counts of what was dropped.

    `sounds` may include quieter sounds; only those >= min_db are hits. `live` is live_play()'s output, and
    `resets` point_resets.find_resets()'s: sounds while the players wait for the next serve are not hits.
    """
    p = {**DEFAULTS, **(params or {})}
    s = [x for x in sounds if x["db"] >= p["min_db"]]
    keep = [x for i, x in enumerate(s)
            if not (i + 1 < len(s) and s[i + 1]["t"] - x["t"] <= p["bounce_before_hit_s"] and s[i + 1]["db"] > x["db"])]
    stats = {"sounds": len(s), "bounce_before_hit": len(s) - len(keep), "serve_bounces": 0, "lone": 0,
             "ends_extended": 0, "tagged_two_points": 0, "resets": len(resets or []), "between_points": 0}
    breaks = [(r["from_s"] + p["reset_slack_s"], r["to_s"] - p["reset_slack_s"]) for r in resets or []]
    if breaks:
        playing = [x for x in keep if not any(a < x["t"] < b for a, b in breaks)]
        stats["between_points"] = len(keep) - len(playing)
        keep = playing
    groups, cur = [], []
    for x in keep:
        if cur and (x["t"] - cur[-1]["t"] > p["rally_gap_s"] or any(cur[-1]["t"] <= (a + b) / 2 <= x["t"] for a, b in breaks)):
            groups.append(cur)
            cur = []
        cur.append(x)
    if cur:
        groups.append(cur)
    kept_groups = []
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
        kept_groups.append(g)

    step = p["live_step_s"]
    rallies, previous = [], -np.inf
    serves = [r["to_s"] for r in resets or [] if r["serve"]]
    for k, g in enumerate(kept_groups):
        first, last = g[0]["t"], g[-1]["t"]
        over = min((a for a, _ in breaks if a >= last), default=None)       # when the players walked back
        end = last + p["tail_s"] if over is None else min(last + p["tail_s"], max(last, over))
        if live is not None:
            nxt = kept_groups[k + 1][0]["t"] if k + 1 < len(kept_groups) else (duration_s or last + 60.0)
            cap = min(last + p["extend_max_s"], nxt - p["next_rally_margin_s"], *([over] if over is not None else []))
            t = end
            while t < cap and live[min(len(live) - 1, int(t / step))]:
                t += step
            pushed = min(cap, t + p["extend_pad_s"]) if t > end else end
            if pushed > end + 0.05:
                stats["ends_extended"] += 1
                end = pushed
        serve = max((t for t in serves if previous < t <= first + p["reset_slack_s"]), default=None)
        start = first - p["lead_s"] if serve is None or first - serve > p["serve_seen_s"] else min(first - p["lead_s"], serve)
        tags = []
        gaps = [b["t"] - a["t"] for a, b in zip(g, g[1:])]
        if gaps and max(gaps) >= p["check_gap_s"]:
            tags.append(TAG_TWO_POINTS)
            stats["tagged_two_points"] += 1
        if start <= p["edge_s"]:
            tags.append(TAG_CUT_START)
        if duration_s is not None and end >= duration_s - p["edge_s"]:
            tags.append(TAG_CUT_END)
        if duration_s is not None:
            end = min(end, duration_s)
        rallies.append({"start_s": max(0.0, start), "end_s": end, "hits": g, "tags": tags})
        previous = last
    return rallies, stats


def detect(video_path: Path, params: dict | None = None, tracks: list[dict] | None = None,
           window: tuple[int, int | None] | None = None, singles: bool = False) -> tuple[list[dict], list[dict], dict]:
    """(rallies, events, info) in the inference result format. All candidates; confidence stays under review level.

    `tracks`: calibrated track records (court positions); without them only the sounds place the rallies.
    `singles`: players often stay at the baseline, so their movement does not show where points end.
    `window`: (start_ms, end_ms) of the file to listen to; times then count from its start, as the tracks' do.
    """
    p = {**DEFAULTS, **(params or {})}
    x, rate = load_audio(video_path)
    if window is not None:
        x = x[int(window[0] * rate / 1000):None if window[1] is None else int(window[1] * rate / 1000)]
        if len(x) < rate:
            raise ValueError("the sound track does not reach this part of the video")
    duration_s = len(x) / rate
    sounds = find_sounds(x, rate, {**p, "min_db": min(p["quiet_db"], p["min_db"])})
    live = live_play(sounds, tracks, duration_s, p)
    resets = None if singles else point_resets.find_resets(tracks, duration_s)
    groups, stats = group_rallies(sounds, p, live, duration_s, resets)
    stats["bounces_by_sound"] = drop_bounces(groups, p)
    rallies, events = [], []
    for g in groups:
        rallies.append({"start_ms": int(round(g["start_s"] * 1000)), "end_ms": int(round(g["end_s"] * 1000)),
                        "confidence": 0.4, "model_version": VERSION, "tags": g["tags"]})
        for h in g["hits"]:
            events.append({"timestamp_ms": int(round(h["t"] * 1000)), "shot_class": "unknown", "actor_track_id": None,
                           # louder sounds are a little more likely to be hits; every one still needs a look
                           "confidence": round(min(0.6, 0.2 + h["db"] / 100), 2), "image_xy": None, "court_xy_m": None,
                           "model_version": VERSION})
    info = {**stats, "rallies": len(rallies), "hits": len(events), "seconds_of_audio": round(duration_s, 1),
            "live_play": live is not None}
    return rallies, events, info
