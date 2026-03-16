#!/usr/bin/env python3
"""
YouTube Video & Transcript Downloader
--------------------------------------
Downloads YouTube videos (any quality) and their transcripts.

Requirements:
    pip install yt-dlp youtube-transcript-api

Usage:
    python youtube_downloader.py                          # interactive mode
    python youtube_downloader.py <url>                    # download video + transcript
    python youtube_downloader.py <url> --transcript-only  # transcript only
    python youtube_downloader.py <url> --video-only       # video only
    python youtube_downloader.py <url> --quality 720      # specific quality
    python youtube_downloader.py <url> --format mp3       # audio only (mp3)
    python youtube_downloader.py <url> --lang es          # transcript language
"""

import argparse
import os
import re
import sys

# ── Dependency check ──────────────────────────────────────────────────────────
def check_dependencies():
    missing = []
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        missing.append("yt-dlp")
    try:
        import youtube_transcript_api  # noqa: F401
    except ImportError:
        missing.append("youtube-transcript-api")
    if missing:
        print(f"[!] Missing packages: {', '.join(missing)}")
        print(f"    Run: pip install {' '.join(missing)}")
        sys.exit(1)

check_dependencies()

import shutil

import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound


# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_video_id(url: str) -> str | None:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11})",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"embed\/([0-9A-Za-z_-]{11})",
        r"shorts\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def sanitize_filename(name: str) -> str:
    """Remove characters that are invalid in file names."""
    return re.sub(r'[\\/*?:"<>|]', "", name).strip()


def progress_hook(d: dict):
    """Display a simple download progress line (Windows-safe)."""
    if d["status"] == "downloading":
        pct = d.get("_percent_str", "?%").strip()
        speed = d.get("_speed_str", "?").strip()
        eta = d.get("_eta_str", "?").strip()
        # Use spaces to overwrite previous line cleanly on Windows
        line = f"  ↓ {pct}  speed: {speed}  ETA: {eta}   "
        print(f"\r{line:<60}", end="", flush=True)
    elif d["status"] == "finished":
        print()  # newline after the progress bar
        print(f"  ✔ Download complete → {d['filename']}")


# ── Video download ────────────────────────────────────────────────────────────
def download_video(url: str, output_dir: str, quality: str, fmt: str) -> str | None:
    """
    Download a YouTube video (or audio) using yt-dlp.

    quality : '1080', '720', '480', '360', '240', '144', or 'best'
    fmt     : 'mp4', 'mkv', 'webm', 'mp3', 'm4a'
    """
    os.makedirs(output_dir, exist_ok=True)

    audio_only = fmt in ("mp3", "m4a")
    has_ffmpeg = shutil.which("ffmpeg") is not None

    if not has_ffmpeg:
        print("  ⚠ ffmpeg not found — using pre-merged streams (quality may be slightly lower).")

    if audio_only:
        if has_ffmpeg:
            ydl_opts = {
                "format": "bestaudio/best",
                "postprocessors": [{
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": fmt,
                    "preferredquality": "192",
                }],
                "outtmpl": os.path.join(output_dir, "%(title)s.%(ext)s"),
                "progress_hooks": [progress_hook],
                "quiet": True,
                "no_warnings": True,
            }
        else:
            # Without ffmpeg, download best pre-merged audio stream as-is
            ydl_opts = {
                "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
                "outtmpl": os.path.join(output_dir, "%(title)s.%(ext)s"),
                "progress_hooks": [progress_hook],
                "quiet": True,
                "no_warnings": True,
            }
    else:
        if has_ffmpeg:
            # Full quality with merging
            if quality == "best":
                fmt_selector = f"bestvideo[ext={fmt}]+bestaudio/best[ext={fmt}]/best"
            else:
                fmt_selector = (
                    f"bestvideo[height<={quality}][ext={fmt}]+bestaudio"
                    f"/bestvideo[height<={quality}]+bestaudio"
                    f"/best[height<={quality}]/best"
                )
            ydl_opts = {
                "format": fmt_selector,
                "merge_output_format": fmt,
                "outtmpl": os.path.join(output_dir, "%(title)s.%(ext)s"),
                "progress_hooks": [progress_hook],
                "quiet": True,
                "no_warnings": True,
            }
        else:
            # No ffmpeg: pick the best single pre-merged stream at or below quality
            if quality == "best":
                fmt_selector = (
                    "best[ext=mp4]/best[ext=webm]/best"
                )
            else:
                fmt_selector = (
                    f"best[height<={quality}][ext=mp4]"
                    f"/best[height<={quality}][ext=webm]"
                    f"/best[height<={quality}]"
                    f"/best[ext=mp4]/best"
                )
            ydl_opts = {
                "format": fmt_selector,
                "outtmpl": os.path.join(output_dir, "%(title)s.%(ext)s"),
                "progress_hooks": [progress_hook],
                "quiet": True,
                "no_warnings": True,
            }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            title = sanitize_filename(info.get("title", "video"))
            print(f"  📹 Title : {title}")
            return title
    except yt_dlp.utils.DownloadError as e:
        print(f"  ✖ Video download failed: {e}")
        return None


# ── Transcript download ───────────────────────────────────────────────────────
def download_transcript(
    video_id: str,
    title: str,
    output_dir: str,
    lang: str,
    save_srt: bool = True,
) -> bool:
    """
    Download the transcript for a YouTube video.
    Saves both a plain .txt and an .srt subtitle file.
    """
    os.makedirs(output_dir, exist_ok=True)
    safe_title = sanitize_filename(title)

    try:
        ytt = YouTubeTranscriptApi()

        # Try requested language first, fall back to any available
        try:
            fetched = ytt.fetch(video_id, languages=[lang])
            used_lang = lang
        except NoTranscriptFound:
            transcript_list = ytt.list(video_id)
            transcript_obj = transcript_list.find_transcript(
                [t.language_code for t in transcript_list]
            )
            fetched = transcript_obj.fetch()
            used_lang = transcript_obj.language_code
            print(f"  ⚠ Language '{lang}' not found — using '{used_lang}' instead.")

        # Normalise: supports both old dicts and new snippet objects
        def to_dict(entry):
            if isinstance(entry, dict):
                return entry
            return {"text": entry.text, "start": entry.start, "duration": entry.duration}

        transcript = [to_dict(e) for e in fetched]

        def fmt_time(seconds: float) -> str:
            """Full SRT timestamp: HH:MM:SS,mmm"""
            h = int(seconds // 3600)
            m = int((seconds % 3600) // 60)
            s = int(seconds % 60)
            ms = int((seconds - int(seconds)) * 1000)
            return f"{h:02}:{m:02}:{s:02},{ms:03}"

        def fmt_time_short(seconds: float) -> str:
            """Compact timestamp: MM:SS or HH:MM:SS (no milliseconds)"""
            h = int(seconds // 3600)
            m = int((seconds % 3600) // 60)
            s = int(seconds % 60)
            return f"{h:02}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}"

        # ── Plain text — token-efficient: one line per entry, start time only ──
        # Example: 00:12 Hello and welcome to this video.
        txt_path = os.path.join(output_dir, f"{safe_title}_transcript_{used_lang}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            for entry in transcript:
                ts = fmt_time_short(entry["start"])
                f.write(f"{ts} {entry['text']}\n")
        print(f"  📄 Transcript (TXT) → {txt_path}")

        # ── SRT subtitle file ───────────────────────────────────────────────
        if save_srt:
            srt_path = os.path.join(output_dir, f"{safe_title}_transcript_{used_lang}.srt")
            with open(srt_path, "w", encoding="utf-8") as f:
                for i, entry in enumerate(transcript, start=1):
                    start = entry["start"]
                    end   = start + entry.get("duration", 2.0)
                    f.write(f"{i}\n{fmt_time(start)} --> {fmt_time(end)}\n{entry['text']}\n\n")
            print(f"  📄 Transcript (SRT) → {srt_path}")

        return True

    except TranscriptsDisabled:
        print("  ✖ Transcripts are disabled for this video.")
    except NoTranscriptFound:
        print("  ✖ No transcript found for this video.")
    except Exception as e:
        print(f"  ✖ Transcript error: {e}")
    return False


# ── Main ──────────────────────────────────────────────────────────────────────
def run(
    url: str,
    output_dir: str = "downloads",
    quality: str = "best",
    fmt: str = "mp4",
    lang: str = "en",
    transcript_only: bool = False,
    video_only: bool = False,
):
    print("\n" + "═" * 55)
    print("  YouTube Downloader")
    print("═" * 55)
    print(f"  URL     : {url}")
    print(f"  Output  : {os.path.abspath(output_dir)}")

    video_id = extract_video_id(url)
    if not video_id:
        print("  ✖ Could not extract video ID from URL.")
        sys.exit(1)
    print(f"  Video ID: {video_id}")
    print("─" * 55)

    title = video_id  # fallback title before we know the real one

    if not transcript_only:
        print(f"\n[1/2] Downloading video  (quality={quality}, format={fmt})")
        fetched_title = download_video(url, output_dir, quality, fmt)
        if fetched_title:
            title = fetched_title

    if not video_only:
        step = "1/1" if transcript_only else "2/2"
        print(f"\n[{step}] Downloading transcript (lang={lang})")
        download_transcript(video_id, title, output_dir, lang)

    print("\n" + "═" * 55)
    print("  Done!")
    print("═" * 55 + "\n")


def interactive():
    """Prompt the user for inputs when no CLI arguments are given."""
    print("\n╔══════════════════════════════════════╗")
    print("║   YouTube Video & Transcript Tool   ║")
    print("╚══════════════════════════════════════╝\n")

    url = input("  Enter YouTube URL: ").strip()
    if not url:
        print("  No URL provided. Exiting.")
        sys.exit(0)

    output_dir = input("  Output folder [downloads]: ").strip() or "downloads"
    quality = input("  Quality (best / 1080 / 720 / 480 / 360) [best]: ").strip() or "best"
    fmt = input("  Format (mp4 / mkv / webm / mp3 / m4a) [mp4]: ").strip() or "mp4"
    lang = input("  Transcript language code [en]: ").strip() or "en"

    mode = input("  Mode (both / video-only / transcript-only) [both]: ").strip().lower() or "both"
    video_only = mode == "video-only"
    transcript_only = mode == "transcript-only"

    run(url, output_dir, quality, fmt, lang, transcript_only, video_only)


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) == 1:
        # No arguments → interactive mode
        interactive()
    else:
        parser = argparse.ArgumentParser(
            description="Download YouTube videos and/or transcripts."
        )
        parser.add_argument("url", help="YouTube video URL")
        parser.add_argument(
            "--output", "-o", default="downloads",
            help="Output directory (default: downloads)"
        )
        parser.add_argument(
            "--quality", "-q", default="best",
            help="Video quality: best, 1080, 720, 480, 360, 240 (default: best)"
        )
        parser.add_argument(
            "--format", "-f", default="mp4",
            help="Output format: mp4, mkv, webm, mp3, m4a (default: mp4)"
        )
        parser.add_argument(
            "--lang", "-l", default="en",
            help="Transcript language code (default: en)"
        )
        parser.add_argument(
            "--transcript-only", action="store_true",
            help="Download transcript only (skip video)"
        )
        parser.add_argument(
            "--video-only", action="store_true",
            help="Download video only (skip transcript)"
        )

        args = parser.parse_args()
        run(
            url=args.url,
            output_dir=args.output,
            quality=args.quality,
            fmt=args.format,
            lang=args.lang,
            transcript_only=args.transcript_only,
            video_only=args.video_only,
        )