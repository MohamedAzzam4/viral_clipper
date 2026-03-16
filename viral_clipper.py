#!/usr/bin/env python3
"""
Viral Clip Extractor — YouTube → Transcript → LLM → Auto-cut Clips
====================================================================

Downloads a YouTube video, analyses its transcript via an LLM on OpenRouter,
identifies the most viral-worthy segments, corrects hallucinated timestamps
by anchoring them to real transcript entries, and cuts clips with ffmpeg.

Requirements
------------
    pip install yt-dlp youtube-transcript-api requests python-dotenv
    # ffmpeg must be on PATH  (https://ffmpeg.org)
    # Create .env with:  OPENROUTER_API_KEY=sk-or-...

Usage
-----
    python viral_clipper.py <youtube_url>
    python viral_clipper.py <url> --model openai/gpt-4o-mini
    python viral_clipper.py <url> --max-clips 7 --min-duration 20 --max-duration 60
    python viral_clipper.py <url> --lang es --quality 720
    python viral_clipper.py <url> --dry-run          # preview clips, don't cut
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════════
#  Dependency gate
# ═══════════════════════════════════════════════════════════════════════════════

def _check_deps():
    missing = []
    for pkg, imp in [("yt-dlp", "yt_dlp"),
                     ("youtube-transcript-api", "youtube_transcript_api"),
                     ("requests", "requests")]:
        try:
            __import__(imp)
        except ImportError:
            missing.append(pkg)
    if missing:
        sys.exit(f"✖ Missing packages: {', '.join(missing)}\n"
                 f"  Run:  pip install {' '.join(missing)}")
    if not shutil.which("ffmpeg"):
        sys.exit("✖ ffmpeg not found on PATH — install from https://ffmpeg.org")

_check_deps()

import requests as _http
import yt_dlp
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  Data structures
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TEntry:
    """One transcript segment."""
    text: str
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass
class Clip:
    """A validated, timestamp-corrected clip."""
    title: str
    start: float
    end: float
    hook: str
    virality_score: int = 0
    start_text: str = ""
    end_text: str = ""

    @property
    def length(self) -> float:
        return self.end - self.start


# ═══════════════════════════════════════════════════════════════════════════════
#  Small helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _vid_id(url: str) -> Optional[str]:
    for pat in [r"(?:v=|\/)([0-9A-Za-z_-]{11})",
                r"youtu\.be\/([0-9A-Za-z_-]{11})",
                r"embed\/([0-9A-Za-z_-]{11})",
                r"shorts\/([0-9A-Za-z_-]{11})"]:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def _safe(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|\n\r\t]', "", name).strip()


def sec2ts(s: float) -> str:
    h, r = divmod(int(s), 3600)
    m, sec = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def ts2sec(ts) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    ts = str(ts).strip().replace(",", ".")
    parts = ts.split(":")
    try:
        p = [float(x) for x in parts]
    except ValueError:
        return 0.0
    if len(p) == 3:
        return p[0] * 3600 + p[1] * 60 + p[2]
    if len(p) == 2:
        return p[0] * 60 + p[1]
    return p[0] if p else 0.0


def _ffprobe_duration(path: str) -> Optional[float]:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=30)
        return float(r.stdout.strip())
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Folder structure helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _get_video_folder(base_dir: str, title: str) -> str:
    """
    Creates:  base_dir/Video Title/
    Returns the path.
    """
    safe_title = _safe(title)[:80]  # cap length for filesystem safety
    folder = os.path.join(base_dir, safe_title)
    os.makedirs(folder, exist_ok=True)
    return folder


def _get_clips_folder(video_folder: str) -> str:
    """
    Creates:  video_folder/clips/
    Returns the path.
    """
    clips = os.path.join(video_folder, "clips")
    os.makedirs(clips, exist_ok=True)
    return clips


def _check_already_downloaded(base_dir: str, video_id: str) -> Optional[str]:
    """
    Check if we already downloaded this video by looking for a
    .video_id marker file inside any subfolder of base_dir.

    Returns the existing video folder path, or None.
    """
    if not os.path.isdir(base_dir):
        return None

    for entry in os.listdir(base_dir):
        folder = os.path.join(base_dir, entry)
        if not os.path.isdir(folder):
            continue
        marker = os.path.join(folder, ".video_id")
        if os.path.isfile(marker):
            with open(marker, "r") as f:
                if f.read().strip() == video_id:
                    return folder
    return None


def _save_video_marker(video_folder: str, video_id: str):
    """Save a hidden marker file so we can detect duplicates later."""
    marker = os.path.join(video_folder, ".video_id")
    with open(marker, "w") as f:
        f.write(video_id)


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — Download video
# ═══════════════════════════════════════════════════════════════════════════════

def download_video(url: str, out_folder: str, quality: str = "480") -> Tuple[str, float, str]:
    """
    Downloads video into out_folder.
    Returns (filepath, duration_secs, title).
    """
    os.makedirs(out_folder, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") is not None

    if quality == "best":
        fmt = "bestvideo+bestaudio/best" if ffmpeg else "best[ext=mp4]/best"
    else:
        fmt = (f"bestvideo[height<={quality}]+bestaudio/best[height<={quality}]/best"
               if ffmpeg
               else f"best[height<={quality}][ext=mp4]/best[height<={quality}]/best")

    opts: dict = {
        "format": fmt,
        "outtmpl": os.path.join(out_folder, "%(title)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
    }
    if ffmpeg:
        opts["merge_output_format"] = "mp4"

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        dur = float(info.get("duration") or 0)
        title = info.get("title", "video")
        fn = ydl.prepare_filename(info)
        path = os.path.splitext(fn)[0] + ".mp4" if ffmpeg else fn
        if not os.path.isfile(path):
            path = fn

    fd = _ffprobe_duration(path)
    if fd:
        dur = fd

    return path, dur, title


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — Fetch transcript
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_transcript(vid: str, lang: str = "en") -> List[TEntry]:
    ytt = YouTubeTranscriptApi()
    try:
        raw = ytt.fetch(vid, languages=[lang])
    except (NoTranscriptFound, TranscriptsDisabled):
        listing = ytt.list(vid)
        avail = list(listing)
        if not avail:
            raise RuntimeError("No transcripts available for this video.")
        raw = avail[0].fetch()
        print(f"  ⚠ '{lang}' unavailable — using '{avail[0].language_code}'")
    except Exception:
        listing = ytt.list(vid)
        avail = list(listing)
        if not avail:
            raise RuntimeError("No transcripts available for this video.")
        raw = avail[0].fetch()

    entries = []
    for e in raw:
        if isinstance(e, dict):
            entries.append(TEntry(e["text"], e["start"], e.get("duration", 2.0)))
        else:
            entries.append(TEntry(e.text, e.start, getattr(e, "duration", 2.0)))

    entries.sort(key=lambda x: x.start)
    return entries


def _transcript_for_llm(entries: List[TEntry]) -> str:
    return "\n".join(f"[{sec2ts(e.start)}] {e.text}" for e in entries)


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — LLM analysis via OpenRouter  (with retries & null-safety)
# ═══════════════════════════════════════════════════════════════════════════════

_SYS = """\
You are a world-class short-form content strategist.  Analyse the video \
transcript below and pick the segments with the highest viral potential \
(TikTok / YouTube Shorts / Reels / X clips).

**Viral indicators:** strong opening hook (question, bold claim, shock), \
emotional peaks (humor, outrage, awe), self-contained stories or arguments, \
quotable / meme-worthy lines, contrarian takes, aha-moments.

**Hard rules — violating any of these makes your output useless:**
1. Use ONLY timestamps that actually appear in the transcript — do NOT \
   hallucinate or interpolate times.
2. Start and end every clip on a natural sentence boundary.
3. For each clip give the EXACT first ~6 words spoken at the start and the \
   EXACT last ~6 words spoken at the end (copied verbatim from the transcript).
4. Each clip must be between {min_dur} and {max_dur} seconds.
5. Return at most {n} clips, ranked by virality (score 1-10).
6. Return **only** the JSON object below — no prose, no markdown fences."""

_USR = """\
Video duration: {dur}

TRANSCRIPT
----------
{txt}

Return exactly this JSON (no other text):
{{
  "clips": [
    {{
      "title": "short punchy title",
      "start_time": "MM:SS",
      "end_time": "MM:SS",
      "start_text": "exact first ~6 words at clip start",
      "end_text": "exact last ~6 words at clip end",
      "hook": "one sentence: why this will go viral",
      "virality_score": 8
    }}
  ]
}}"""


def _call_llm(
    transcript: str,
    duration: float,
    key: str,
    model: str,
    max_clips: int,
    min_dur: int,
    max_dur: int,
    max_retries: int = 3,
) -> List[dict]:

    sys_msg = _SYS.format(min_dur=min_dur, max_dur=max_dur, n=max_clips)
    usr_msg = _USR.format(dur=sec2ts(duration), txt=transcript)

    for attempt in range(1, max_retries + 1):
        print(f"    attempt {attempt}/{max_retries} …", end=" ", flush=True)

        try:
            resp = _http.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "system", "content": sys_msg},
                                 {"role": "user", "content": usr_msg}],
                    "temperature": 0.3,
                    "max_tokens": 4096,
                },
                timeout=180,
            )
        except _http.exceptions.Timeout:
            print("⏱ timeout")
            if attempt < max_retries:
                time.sleep(5 * attempt)
                continue
            sys.exit("  ✖ LLM request timed out after all retries.")
        except _http.exceptions.ConnectionError:
            print("🔌 connection error")
            if attempt < max_retries:
                time.sleep(5 * attempt)
                continue
            sys.exit("  ✖ Cannot reach OpenRouter.")

        # ── HTTP error handling ──
        if resp.status_code == 401:
            sys.exit("  ✖ OpenRouter: invalid API key.")
        if resp.status_code == 402:
            sys.exit("  ✖ OpenRouter: insufficient credits.")
        if resp.status_code == 429:
            wait = 10 * attempt
            print(f"⚠ rate-limited, waiting {wait}s")
            time.sleep(wait)
            continue
        if resp.status_code >= 500:
            print(f"⚠ server error {resp.status_code}")
            if attempt < max_retries:
                time.sleep(5 * attempt)
                continue
            sys.exit(f"  ✖ OpenRouter server error {resp.status_code}")

        try:
            resp.raise_for_status()
        except Exception as e:
            print(f"⚠ HTTP {resp.status_code}")
            if attempt < max_retries:
                time.sleep(5 * attempt)
                continue
            sys.exit(f"  ✖ HTTP error: {e}")

        # ── Parse response ──
        try:
            data = resp.json()
        except json.JSONDecodeError:
            print("⚠ invalid JSON response from API")
            if attempt < max_retries:
                time.sleep(3)
                continue
            sys.exit("  ✖ OpenRouter returned non-JSON response.")

        # ── Check for API-level errors ──
        if "error" in data:
            err_msg = data["error"].get("message", str(data["error"]))
            print(f"⚠ API error: {err_msg}")
            if attempt < max_retries:
                time.sleep(5 * attempt)
                continue
            sys.exit(f"  ✖ OpenRouter error: {err_msg}")

        # ── Extract content (the line that was crashing!) ──
        choices = data.get("choices", [])
        if not choices:
            print("⚠ empty choices")
            if attempt < max_retries:
                time.sleep(3)
                continue
            sys.exit("  ✖ LLM returned no choices.")

        body = choices[0].get("message", {}).get("content")

        # ── Handle None / empty content ──
        if body is None or body.strip() == "":
            print("⚠ empty response (model returned nothing)")
            if attempt < max_retries:
                wait = 5 * attempt
                print(f"    waiting {wait}s before retry …")
                time.sleep(wait)
                continue
            sys.exit(
                "  ✖ LLM returned empty content after all retries.\n"
                "    This often happens with free models.\n"
                "    Try:\n"
                "      --model google/gemini-2.5-flash\n"
                "      --model deepseek/deepseek-chat\n"
                "      --model openai/gpt-4o-mini"
            )

        # ── Extract JSON from response ──
        body = body.strip()
        # strip markdown fences
        body = re.sub(r"^```(?:json)?\s*", "", body)
        body = re.sub(r"\s*```\s*$", "", body)
        # find outermost { … }
        i, j = body.find("{"), body.rfind("}")
        if i != -1 and j != -1:
            body = body[i:j + 1]

        try:
            clips = json.loads(body).get("clips", [])
        except json.JSONDecodeError:
            print(f"⚠ malformed JSON from model")
            if attempt < max_retries:
                time.sleep(3)
                continue
            print(f"  Response excerpt:\n{body[:500]}")
            sys.exit("  ✖ Could not parse LLM output as JSON.")

        if not clips:
            print("⚠ no clips in response")
            if attempt < max_retries:
                time.sleep(3)
                continue
            sys.exit("  ✖ LLM returned empty clips array.")

        print(f"✔ got {len(clips)} clip(s)")
        return clips

    sys.exit("  ✖ All LLM retries exhausted.")


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — Timestamp correction & validation
# ═══════════════════════════════════════════════════════════════════════════════

def _snap_nearest(entries: List[TEntry], t: float) -> TEntry:
    starts = [e.start for e in entries]
    idx = bisect.bisect_left(starts, t)
    cands = []
    if idx > 0:
        cands.append((abs(entries[idx - 1].start - t), entries[idx - 1]))
    if idx < len(entries):
        cands.append((abs(entries[idx].start - t), entries[idx]))
    return min(cands, key=lambda c: c[0])[1]


def _text_search(
    entries: List[TEntry],
    needle: str,
    near: float,
    window: float = 60.0,
    want_end: bool = False,
) -> Optional[float]:
    if not needle or len(needle.strip()) < 3:
        return None

    nl = needle.lower().strip()
    best_t: Optional[float] = None
    best_sc = 0.0

    for i, e in enumerate(entries):
        if abs(e.start - near) > window:
            continue
        for span in range(1, min(5, len(entries) - i + 1)):
            chunk = " ".join(entries[i + k].text for k in range(span)).lower()

            if nl in chunk:
                sc = 1.0
            else:
                sc = SequenceMatcher(
                    None, nl, chunk[:len(nl) * 3]
                ).ratio()

            penalty = abs(e.start - near) / window * 0.15
            adj = sc - penalty

            if adj > best_sc and sc > 0.35:
                best_sc = adj
                last = entries[min(i + span - 1, len(entries) - 1)]
                best_t = last.end if want_end else e.start

    return best_t


def correct_timestamps(
    raw: List[dict],
    entries: List[TEntry],
    vid_dur: float,
    pad: float = 0.25,
    min_len: float = 10.0,
    max_len: float = 180.0,
) -> List[Clip]:

    out: List[Clip] = []

    for r in raw:
        try:
            rs = ts2sec(r.get("start_time", "0:00"))
            re_ = ts2sec(r.get("end_time", "1:00"))
        except Exception:
            print(f"  ⚠ Bad timestamps in '{r.get('title','?')}' — skipped")
            continue

        st_txt = r.get("start_text", "")
        en_txt = r.get("end_text", "")

        # Pass A: text anchor
        found_s = _text_search(entries, st_txt, rs, window=60, want_end=False)
        found_e = _text_search(entries, en_txt, re_, window=60, want_end=True)

        start = found_s if found_s is not None else _snap_nearest(entries, rs).start
        end = found_e if found_e is not None else _snap_nearest(entries, re_).end

        # pad & clamp
        start = max(0.0, start - pad)
        end = min(vid_dur, end + pad)

        # validate
        if end <= start:
            print(f"  ⚠ '{r.get('title','?')}' — end ≤ start after correction → skipped")
            continue
        d = end - start
        if d < min_len:
            print(f"  ⚠ '{r.get('title','?')}' — {d:.1f}s < min {min_len}s → skipped")
            continue
        if d > max_len:
            print(f"  ⚠ '{r.get('title','?')}' — {d:.1f}s > max {max_len}s → capped")
            end = start + max_len

        out.append(Clip(
            title=r.get("title", f"clip_{len(out)+1}"),
            start=round(start, 2),
            end=round(end, 2),
            hook=r.get("hook", ""),
            virality_score=int(r.get("virality_score", 5)),
            start_text=st_txt,
            end_text=en_txt,
        ))

    out.sort(key=lambda c: c.virality_score, reverse=True)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — Cut clips with ffmpeg
# ═══════════════════════════════════════════════════════════════════════════════

def _cut(video: str, clip: Clip, dest: str) -> bool:
    pre = max(0.0, clip.start - 5.0)
    offset = clip.start - pre

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{pre:.3f}",
        "-i", video,
        "-ss", f"{offset:.3f}",
        "-t", f"{clip.length:.3f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        "-avoid_negative_ts", "make_zero",
        "-loglevel", "warning",
        dest,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"    ✖ ffmpeg: {r.stderr.strip()[:250]}")
        return False
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run(
    url: str,
    api_key: str,
    output_dir: str = "downloads",
    quality: str = "480",
    lang: str = "en",
    model: str = "google/gemini-2.5-flash",
    max_clips: int = 5,
    min_dur: int = 30,
    max_dur: int = 90,
    dry_run: bool = False,
):
    bar = "═" * 64
    print(f"\n{bar}")
    print("  🎬  Viral Clip Extractor")
    print(bar)
    print(f"  URL     : {url}")
    print(f"  Model   : {model}")
    print(f"  Quality : {quality}p")
    print(f"  Clips   : {min_dur}–{max_dur}s × up to {max_clips}")
    print(f"{'─' * 64}")

    vid = _vid_id(url)
    if not vid:
        sys.exit("  ✖ Cannot extract video ID from that URL.")

    # ── Check if already downloaded ──────────────────────────────────────
    existing = _check_already_downloaded(output_dir, vid)
    if existing:
        print(f"\n  ⚠ This video was already downloaded!")
        print(f"    Folder: {existing}")
        choice = input("    Re-process anyway? (y/N): ").strip().lower()
        if choice != "y":
            print("  ⏭ Skipped.")
            return

        # Find existing video file in that folder
        video_files = [f for f in os.listdir(existing)
                       if f.endswith((".mp4", ".mkv", ".webm"))
                       and not os.path.isdir(os.path.join(existing, f))]

        if video_files:
            vpath = os.path.join(existing, video_files[0])
            duration = _ffprobe_duration(vpath) or 0
            title = os.path.splitext(video_files[0])[0]
            video_folder = existing
            print(f"  ✔ Using existing: {vpath}")
            print(f"  ✔ Duration: {sec2ts(duration)}")
        else:
            # Video file missing, re-download
            existing = None

    if not existing:
        # ── 1. Download ──────────────────────────────────────────────────
        print("\n[1/5] 📥  Downloading video …")

        # First download to temp location to get the title
        temp_dir = os.path.join(output_dir, "_temp_download")
        vpath, duration, title = download_video(url, temp_dir, quality)

        # Create proper folder structure: downloads/Video Title/
        video_folder = _get_video_folder(output_dir, title)

        # Move video file to its proper folder
        final_vpath = os.path.join(video_folder, os.path.basename(vpath))
        if os.path.abspath(vpath) != os.path.abspath(final_vpath):
            shutil.move(vpath, final_vpath)
        vpath = final_vpath

        # Clean up temp dir
        try:
            if os.path.isdir(temp_dir) and not os.listdir(temp_dir):
                os.rmdir(temp_dir)
        except OSError:
            pass

        # Save marker for duplicate detection
        _save_video_marker(video_folder, vid)

        print(f"  ✔ {vpath}")
        print(f"  ✔ Duration: {sec2ts(duration)}")
    else:
        video_folder = existing

    # ── Adapt clip constraints to video length ───────────────────────────
    if duration < 120:
        min_dur = max(10, min_dur // 3)
        max_dur = min(60, int(duration * 0.7))
        max_clips = min(max_clips, 2)
        print(f"  ℹ Short video — adjusted to {min_dur}–{max_dur}s, ≤{max_clips} clips")
    elif duration < 300:
        min_dur = max(15, min_dur // 2)
        max_dur = min(max_dur, int(duration * 0.5))
        max_clips = min(max_clips, 4)
        print(f"  ℹ Medium video — adjusted to {min_dur}–{max_dur}s, ≤{max_clips} clips")

    # ── 2. Transcript ────────────────────────────────────────────────────
    print("\n[2/5] 📝  Fetching transcript …")
    entries = fetch_transcript(vid, lang)
    if not entries:
        sys.exit("  ✖ Empty transcript.")
    print(f"  ✔ {len(entries)} entries → {sec2ts(entries[-1].end)}")

    # ── 3. LLM ───────────────────────────────────────────────────────────
    print(f"\n[3/5] 🧠  Analysing with {model} …")
    llm_txt = _transcript_for_llm(entries)
    suggestions = _call_llm(llm_txt, duration, api_key, model,
                            max_clips, min_dur, max_dur)
    print(f"  ✔ LLM returned {len(suggestions)} clip(s)")
    if not suggestions:
        sys.exit("  ✖ No clips suggested — try a different model or video.")

    # ── 4. Correct timestamps ────────────────────────────────────────────
    print("\n[4/5] 🔧  Correcting timestamps …")
    clips = correct_timestamps(suggestions, entries, duration,
                               min_len=min_dur, max_len=max_dur)
    if not clips:
        sys.exit("  ✖ All clips invalid after correction.")
    print(f"  ✔ {len(clips)} clip(s) validated\n")

    for i, c in enumerate(clips, 1):
        print(f"    {i}. [{sec2ts(c.start)} → {sec2ts(c.end)}]  "
              f"{c.length:.0f}s  score={c.virality_score}/10")
        print(f"       \"{c.title}\"")
        print(f"       {c.hook}")

    # ── Save manifest ────────────────────────────────────────────────────
    clips_out = _get_clips_folder(video_folder)

    manifest = {
        "source": url,
        "video_id": vid,
        "video_duration": duration,
        "model": model,
        "clips": [
            {
                "index": i,
                "title": c.title,
                "start": c.start,
                "end": c.end,
                "duration": round(c.length, 2),
                "virality_score": c.virality_score,
                "hook": c.hook,
                "start_text": c.start_text,
                "end_text": c.end_text,
            }
            for i, c in enumerate(clips, 1)
        ],
    }

    mpath = os.path.join(clips_out, "clips_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\n  📋 Manifest → {mpath}")

    if dry_run:
        print(f"\n  ⏭  Dry run — skipping ffmpeg cuts.")
        print(f"\n{bar}\n  ✅  Done (dry run)\n{bar}\n")
        return

    # ── 5. Cut ───────────────────────────────────────────────────────────
    print(f"\n[5/5] ✂️   Cutting clips …")
    saved = 0
    for i, c in enumerate(clips, 1):
        safe = _safe(c.title)[:55] or f"clip_{i}"
        dest = os.path.join(clips_out, f"{i:02d}_{safe}.mp4")
        print(f"\n  ✂ {i}/{len(clips)}  \"{c.title}\"")
        print(f"    ⏱ {sec2ts(c.start)} → {sec2ts(c.end)}  ({c.length:.1f}s)")

        if _cut(vpath, c, dest):
            mb = os.path.getsize(dest) / 1_048_576
            print(f"    ✔ → {dest}  ({mb:.1f} MB)")
            saved += 1
        else:
            print("    ✖ cut failed")

    print(f"\n{bar}")
    print(f"  ✅  {saved}/{len(clips)} clips saved to  {clips_out}")
    print(f"{bar}\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI / Interactive
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    default_model = os.getenv("MODEL", "google/gemini-2.5-flash")

    if len(sys.argv) == 1:
        # ── interactive ──
        print("\n╔═══════════════════════════════════════════╗")
        print("║   🎬 Viral Clip Extractor — Interactive   ║")
        print("╚═══════════════════════════════════════════╝\n")

        url = input("  YouTube URL: ").strip()
        if not url:
            sys.exit(0)

        key = (input("  OpenRouter API key (Enter to use env var): ").strip()
               or os.getenv("OPENROUTER_API_KEY", ""))
        if not key:
            sys.exit("  ✖ No API key. Set OPENROUTER_API_KEY in .env")

        model = (input(f"  Model [{default_model}]: ").strip()
                 or default_model)
        quality = (input("  Video quality (480/720/1080/best) [480]: ").strip()
                   or "480")
        lang = input("  Transcript lang [en]: ").strip() or "en"
        mx = int(input("  Max clips [5]: ").strip() or "5")

        run(url, key, model=model, quality=quality, lang=lang, max_clips=mx)
    else:
        # ── argparse ──
        p = argparse.ArgumentParser(
            description="Viral Clip Extractor — YouTube → auto-cut viral clips")
        p.add_argument("url", help="YouTube URL")
        p.add_argument("--api-key", default=os.getenv("OPENROUTER_API_KEY", ""),
                        help="OpenRouter key (default: $OPENROUTER_API_KEY)")
        p.add_argument("--model", default=default_model)
        p.add_argument("--output", "-o", default="downloads")
        p.add_argument("--quality", "-q", default="480",
                        help="Video quality: best, 1080, 720, 480, 360 (default: 480)")
        p.add_argument("--lang", "-l", default="en")
        p.add_argument("--max-clips", type=int, default=5)
        p.add_argument("--min-duration", type=int, default=30,
                        help="Min clip seconds (default 30)")
        p.add_argument("--max-duration", type=int, default=90,
                        help="Max clip seconds (default 90)")
        p.add_argument("--dry-run", action="store_true",
                        help="Analyse only — don't cut videos")
        a = p.parse_args()

        if not a.api_key:
            sys.exit("✖ Set --api-key or OPENROUTER_API_KEY in .env")

        run(
            url=a.url,
            api_key=a.api_key,
            output_dir=a.output,
            quality=a.quality,
            lang=a.lang,
            model=a.model,
            max_clips=a.max_clips,
            min_dur=a.min_duration,
            max_dur=a.max_duration,
            dry_run=a.dry_run,
        )


if __name__ == "__main__":
    main()