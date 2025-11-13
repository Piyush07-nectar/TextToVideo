from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from google import genai
from huggingface_hub import InferenceClient
from PIL import Image
try:
    import pyttsx3  # type: ignore
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit("❌ pyttsx3 is not installed. Run `pip install pyttsx3`.") from exc

try:
    from pydub import AudioSegment  # type: ignore
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit("❌ pydub is not installed. Run `pip install pydub` and ensure ffmpeg is on PATH.") from exc


PROJECT_ROOT = Path(__file__).parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
NARRATIONS_DIR = PROJECT_ROOT / "narrations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
NARRATIONS_DIR.mkdir(parents=True, exist_ok=True)

# Read Google API key from environment variable
# Set it with: setx GENAI_API_KEY "your_api_key" (Windows) or export GENAI_API_KEY="your_api_key" (Linux/Mac)
API_KEY = os.environ.get("GENAI_API_KEY", "")
MODEL_NAME = "gemini-2.5-flash"

MAX_WORDS_PER_LINE = 10
WORDS_PER_CAPTION = 12

VOICE_GAIN_DB = 4.0
VOICE_GENDER = "male"
RATE_WPM = 130
DUCK_DB = 6.0
BACKGROUND_FADE_MS = 2000

BACKGROUND_TRACKS: List[Path] = [
    PROJECT_ROOT / "birds-and-animals.mp3",
    PROJECT_ROOT / "birds-and-water.wav",
]
CONTENT="""Create the full content of a 15-minute YouTube video titled 
'Gentle Morning Yoga Flow for Beginners'.

Structure:
1. Divide the script into clear time segments like [0:00-1:00], [1:00-3:00], etc.
2. Each segment should have:
   - Voiceover narration (soft and mindful)
3. End with outro and call-to-action.
Tone: calm, professional, beginner-friendly."""
TIMED_TEMP_DIR = Path(tempfile.gettempdir()) / "tts_srt_tmp"
SEGMENT_RE = re.compile(
    r"\[\s*(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})\s*\]\s*(.*?)(?=\n---|\Z)",
    re.DOTALL | re.IGNORECASE,
)
SRT_TIME_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})")

# Read Hugging Face token from environment variable
# Set it with: setx HF_TOKEN "hf_your_token_here" (Windows) or export HF_TOKEN="hf_your_token_here" (Linux/Mac)
HF_TOKEN = os.environ.get("HF_TOKEN", "")


def parse_timecode(value: str) -> int:
    minutes, seconds = value.split(":")
    return int(minutes) * 60 + int(seconds)


def fmt_srt_time(total_seconds: int) -> str:
    td = timedelta(seconds=total_seconds)
    total = int(td.total_seconds())
    hh = total // 3600
    mm = (total % 3600) // 60
    ss = total % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d},000"


def clean(text: str) -> str:
    # Remove all asterisks
    text = text.replace("*", "")
    # Remove visuals: and voiceover: labels (case-insensitive)
    text = re.sub(r"visuals\s*:", "", text, flags=re.IGNORECASE)
    text = re.sub(r"voiceover\s*:", "", text, flags=re.IGNORECASE)
    # Remove time segments like [0:30-1:30]
    text = re.sub(r"\[\s*\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\s*\]", "", text)
    # Normalize whitespace
    return re.sub(r"\s+", " ", text).strip()


def sentence_split(text: str) -> list[str]:
    return [chunk.strip() for chunk in re.split(r"(?<=[.!?])\s+", text) if chunk.strip()]


def chunk_words(text: str, max_words: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def extract_segments(full_text: str) -> list[dict[str, object]]:
    segments = []
    for start, end, body in SEGMENT_RE.findall(full_text):
        # Clean the body first to remove *, visuals:, voiceover:, and time segments
        body = clean(body)
        # Try to extract voiceover narration text, but if not found, use cleaned body
        voice_match = re.search(
            r"Voiceover\s+Narration.*?:\s*(.*)", body, re.DOTALL | re.IGNORECASE
        )
        voice_text = clean(voice_match.group(1)) if voice_match else body
        segments.append(
            {
                "start": start,
                "end": end,
                "start_s": parse_timecode(start),
                "end_s": parse_timecode(end),
                "duration": parse_timecode(end) - parse_timecode(start),
                "voice": voice_text,
            }
        )
    return segments


def make_teleprompter(segments: list[dict[str, object]], max_words: int) -> str:
    lines: list[str] = []
    for idx, segment in enumerate(segments):
        # Only add transition text for sections after the first one
        if idx > 0:
            lines.append("Let's move to different section")
        for sentence in sentence_split(str(segment["voice"])):
            lines.extend(chunk_words(sentence, max_words))
        lines.append("")
    return "\n".join(lines)


def make_srt(segments: list[dict[str, object]], words_per_caption: int) -> str:
    srt_lines: list[str] = []
    caption_index = 1
    for segment in segments:
        words = str(segment["voice"]).split()
        if not words:
            continue

        total = len(words)
        num_captions = max(1, (total + words_per_caption - 1) // words_per_caption)
        segment_duration = int(segment["duration"])
        seconds_per_caption = segment_duration / num_captions if num_captions else 0

        for idx in range(num_captions):
            start_word = idx * words_per_caption
            end_word = min((idx + 1) * words_per_caption, total)
            caption_text = " ".join(words[start_word:end_word])

            start_time = segment["start_s"] + idx * seconds_per_caption
            end_time = segment["start_s"] + (idx + 1) * seconds_per_caption

            srt_lines.append(
                f"{caption_index}\n"
                f"{fmt_srt_time(int(start_time))} --> {fmt_srt_time(int(end_time))}\n"
                f"{caption_text}\n"
            )
            caption_index += 1

    return "\n".join(srt_lines)


def generate_voiceover() -> Path:
    client = genai.Client(api_key=API_KEY)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=CONTENT,
    )

    text = response.text or ""
    print(text)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_path = PROJECT_ROOT / f"gemini_output_{timestamp}.voiceover.txt"
    raw_path.write_text(text, encoding="utf-8")
    print(f"✅ Voiceover saved to: {raw_path}")
    return raw_path


def process_voiceover(raw_path: Path) -> tuple[Path, Path]:
    segments = extract_segments(raw_path.read_text(encoding="utf-8"))
    if not segments:
        raise SystemExit("❌ No segments found. Ensure the script contains [0:00-1:00] blocks.")

    teleprompter_text = make_teleprompter(segments, MAX_WORDS_PER_LINE)
    subtitles_text = make_srt(segments, WORDS_PER_CAPTION)

    teleprompter_path = OUTPUT_DIR / f"{raw_path.stem}.teleprompter.txt"
    subtitles_path = OUTPUT_DIR / f"{raw_path.stem}.subtitles.srt"

    teleprompter_path.write_text(teleprompter_text, encoding="utf-8")
    subtitles_path.write_text(subtitles_text, encoding="utf-8")

    print(f"✅ Teleprompter saved to: {teleprompter_path}")
    print(f"✅ Subtitles saved to: {subtitles_path}")
    return teleprompter_path, subtitles_path


def _srt_time_to_ms(timecode: str) -> int:
    match = SRT_TIME_RE.match(timecode)
    if not match:
        raise ValueError(f"Invalid SRT time: {timecode}")
    hh, mm, ss, ms = map(int, match.groups())
    return ((hh * 3600) + (mm * 60) + ss) * 1000 + ms


def _parse_srt(path: Path) -> List[Tuple[int, int, str]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    entries: List[Tuple[int, int, str]] = []
    blocks = re.split(r"\n\s*\n", raw_text)
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue

        if "-->" in lines[1]:
            time_line = lines[1]
            body_lines = lines[2:]
        else:
            time_line = lines[0]
            body_lines = lines[1:]

        if "-->" not in time_line:
            continue

        start_raw, end_raw = (part.strip() for part in time_line.split("-->", 1))
        try:
            start_ms = _srt_time_to_ms(start_raw)
            end_ms = _srt_time_to_ms(end_raw)
        except ValueError:
            continue

        text = re.sub(r"\s+", " ", " ".join(body_lines)).strip()
        if not text:
            continue

        entries.append((start_ms, end_ms, text))

    entries.sort(key=lambda item: item[0])
    return entries


def _loop_to_length(segment: AudioSegment, target_ms: int) -> AudioSegment:
    if len(segment) >= target_ms:
        return segment[:target_ms]
    loops = (target_ms // len(segment)) + 1
    return (segment * loops)[:target_ms]


def _expand_gains(gains: Optional[List[float]], count: int, default: float) -> List[float]:
    if not gains:
        return [default] * count
    values = list(gains)
    if len(values) < count:
        values.extend([values[-1]] * (count - len(values)))
    elif len(values) > count:
        values = values[:count]
    return values


def _prepare_backgrounds(
    backgrounds: Iterable[Path],
    duration_ms: int,
    *,
    gains: Optional[List[float]],
    fade_ms: int,
) -> Optional[AudioSegment]:
    paths = [Path(bg) for bg in backgrounds]
    if not paths:
        return None

    mix: Optional[AudioSegment] = None
    gain_values = _expand_gains(gains, len(paths), default=-12.0)

    for idx, bg_path in enumerate(paths):
        if not bg_path.exists():
            print(f"⚠️ Background missing, skipping: {bg_path}")
            continue
        track = AudioSegment.from_file(bg_path).set_frame_rate(44100).set_channels(2)
        track = track + gain_values[idx]
        track = _loop_to_length(track, duration_ms)
        mix = track if mix is None else mix.overlay(track)

    if mix is None:
        return None
    return mix.fade_in(fade_ms).fade_out(fade_ms)


def _select_voice(engine: pyttsx3.Engine, desired_gender: str) -> None:
    voices = engine.getProperty("voices") or []
    desired = (desired_gender or "").lower()
    for voice in voices:
        descriptor = f"{getattr(voice, 'name', '')} {getattr(voice, 'id', '')}".lower()
        if desired and desired in descriptor:
            try:
                engine.setProperty("voice", voice.id)
            except Exception:
                pass
            return


def _render_caption_to_wav(
    caption_text: str,
    destination: Path,
    *,
    rate_wpm: int,
    desired_gender: str,
    timeout_seconds: int = 25,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        try:
            destination.unlink()
        except Exception:
            pass

    engine: Optional[pyttsx3.Engine] = None
    try:
        engine = pyttsx3.init()
        _select_voice(engine, desired_gender)
        engine.setProperty("rate", rate_wpm)
        engine.save_to_file(caption_text, str(destination))
        engine.runAndWait()
        try:
            engine.stop()
        except Exception:
            pass
    except Exception as exc:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        raise SystemExit(f"TTS engine error: {exc}") from exc

    start_time = time.time()
    last_size = -1
    stable_reads = 0
    while True:
        if destination.exists():
            try:
                current_size = destination.stat().st_size
            except Exception:
                current_size = -1

            if current_size > 100:
                if current_size == last_size:
                    stable_reads += 1
                else:
                    stable_reads = 0
                last_size = current_size
                if stable_reads >= 3:
                    break

        if time.time() - start_time > timeout_seconds:
            raise SystemExit(f"TTS timeout: {destination} not completed after {timeout_seconds}s")
        time.sleep(0.2)


def generate_timed_narration(subtitles_path: Path, raw_stem: str) -> Optional[Path]:
    if not subtitles_path.exists():
        print(f"⚠️ Subtitles not found; skipping timed narration ({subtitles_path}).")
        return None

    captions = _parse_srt(subtitles_path)
    if not captions:
        print("⚠️ No captions parsed; skipping timed narration.")
        return None

    if TIMED_TEMP_DIR.exists():
        try:
            shutil.rmtree(TIMED_TEMP_DIR)
        except Exception:
            pass
    TIMED_TEMP_DIR.mkdir(parents=True, exist_ok=True)

    wav_segments: List[Tuple[int, int, Path]] = []
    print("Rendering captions to temporary WAV files...")
    for index, (start_ms, end_ms, text) in enumerate(captions, start=1):
        if not text:
            continue
        wav_path = TIMED_TEMP_DIR / f"cap_{index:03d}.wav"
        print(f"  {index}: {start_ms}ms -> {end_ms}ms len={len(text)} -> {wav_path.name}")
        _render_caption_to_wav(
            text,
            wav_path,
            rate_wpm=RATE_WPM,
            desired_gender=VOICE_GENDER,
        )
        wav_segments.append((start_ms, end_ms, wav_path))

    if not wav_segments:
        print("⚠️ Timed narration produced no segments.")
        return None

    final_duration = max(end for _, end, _ in wav_segments)
    narration_mix = AudioSegment.silent(duration=final_duration, frame_rate=44100).set_channels(2)

    for start_ms, end_ms, wav_path in wav_segments:
        segment = (
            AudioSegment.from_file(wav_path)
            .set_frame_rate(44100)
            .set_channels(2)
            + VOICE_GAIN_DB
        )
        max_allowed = end_ms - start_ms
        if len(segment) > max_allowed + 500:
            segment = segment[:max_allowed]
        narration_mix = narration_mix.overlay(segment, position=start_ms)

    background_mix = _prepare_backgrounds(
        BACKGROUND_TRACKS,
        final_duration,
        gains=[-12.0] * len(BACKGROUND_TRACKS) if BACKGROUND_TRACKS else None,
        fade_ms=BACKGROUND_FADE_MS,
    )

    final_mix = (
        (background_mix - DUCK_DB).overlay(narration_mix)
        if background_mix
        else narration_mix
    )

    timed_output = NARRATIONS_DIR / f"{raw_stem}.timed.mp3"
    final_mix.export(timed_output, format="mp3", bitrate="192k")
    print(f"✅ Exported timed narration to: {timed_output}")

    try:
        shutil.rmtree(TIMED_TEMP_DIR)
    except Exception:
        pass

    return timed_output


def text_to_mp3(
    input_path: Path,
    output_path: Path,
    *,
    rate: int = 130,
    voice_gender: str = "male",
    backgrounds: Optional[list[Path]] = None,
    background_gains: Optional[List[float]] = None,
    background_fade: int = 2000,
    voice_gain: float = 4.0,
    ducking: float = 6.0,
) -> None:
    text = input_path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"❌ Input file '{input_path}' is empty.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    engine = pyttsx3.init()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        temp_voice_path = Path(tmp_file.name)

    try:
        default_rate = engine.getProperty("rate")
        engine.setProperty("rate", rate)
        print(f"🗣️ Speech rate set to {rate} wpm (default was {default_rate})")

        _select_voice(engine, voice_gender)
        engine.save_to_file(text, str(temp_voice_path))
        engine.runAndWait()

        narration = AudioSegment.from_file(temp_voice_path).set_frame_rate(44100).set_channels(2) + voice_gain
        background_mix = _prepare_backgrounds(
            backgrounds or [],
            len(narration),
            gains=background_gains,
            fade_ms=background_fade,
        )
        final = (background_mix - ducking).overlay(narration) if background_mix else narration
        final.export(output_path, format="mp3", bitrate="192k")
        print(f"✅ Saved narration to: {output_path}")
    finally:
        engine.stop()
        temp_voice_path.unlink(missing_ok=True)


def generate_image(prompt: str) -> Path:
    """Generate an image using Hugging Face FLUX model."""
    if not HF_TOKEN:
        print("⚠️ HF_TOKEN not set, skipping image generation")
        return PROJECT_ROOT / "asan.jpg"  # fallback to default image
    
    try:
        hf_client = InferenceClient(api_key=HF_TOKEN)
        print("🎨 Generating image with FLUX...")
        image = hf_client.text_to_image(
            prompt,
            model="black-forest-labs/FLUX.1-dev",
            num_inference_steps=30
        )
        image_path = PROJECT_ROOT / "flux_output.png"
        image.save(str(image_path))
        print(f"✅ Image saved as: {image_path}")
        return image_path
    except Exception as e:
        print(f"⚠️ Image generation failed: {e}, using default image")
        return PROJECT_ROOT / "asan.jpg"


def create_video_from_still(image_path: Path, audio_path: Path, output_path: Path) -> None:
    """Create an MP4 by pairing a still image with an audio narration using ffmpeg."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-y",
        "-loop", "1",
        "-framerate", "1",
        "-i", str(image_path),
        "-i", str(audio_path),
        "-c:v", "libx264",
        "-tune", "stillimage",
        "-c:a", "aac",
        "-pix_fmt", "yuv420p",
        "-shortest",
        "-movflags", "+faststart",
        str(output_path),
    ]

    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(
            f"❌ ffmpeg failed to create the video:\n"
            f"Command: {' '.join(command)}\n"
            f"Stdout:\n{result.stdout}\nStderr:\n{result.stderr}"
        )
    print(f"🎬 Saved video to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Gemini voiceover, teleprompter, subtitles, and narration audio assets."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to an existing voiceover script. If omitted, a new one is generated.",
    )
    parser.add_argument(
        "--timed-only",
        action="store_true",
        help="Skip generation and reuse the most recent subtitles to build a timed narration only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.timed_only:
        subtitles = max(OUTPUT_DIR.glob("*.subtitles.srt"), default=None)
        if not subtitles:
            raise SystemExit("❌ No subtitles found in outputs/. Run without --timed-only first.")
        stem = subtitles.stem.replace(".subtitles", "")
        generate_timed_narration(subtitles, stem)
        return

    if args.input:
        raw_script_path = args.input
        if not raw_script_path.exists():
            raise SystemExit(f"❌ Input file '{raw_script_path}' not found.")
    else:
        raw_script_path = generate_voiceover()

    teleprompter_path, subtitles_path = process_voiceover(raw_script_path)

    # Generate narration MP3
    plain_output = NARRATIONS_DIR / f"{raw_script_path.stem}.mp3"
    text_to_mp3(
        teleprompter_path,
        plain_output,
        rate=RATE_WPM,
        voice_gender=VOICE_GENDER,
        backgrounds=BACKGROUND_TRACKS,
        background_gains=[-12.0] * len(BACKGROUND_TRACKS),
        background_fade=BACKGROUND_FADE_MS,
        voice_gain=VOICE_GAIN_DB,
        ducking=DUCK_DB,
    )

    # Generate image from prompt
    image_path = generate_image(CONTENT)
    
    # Create video from image and audio
    video_output = PROJECT_ROOT / "output.mp4"
    create_video_from_still(image_path, plain_output, video_output)


if __name__ == "__main__":
    main()

