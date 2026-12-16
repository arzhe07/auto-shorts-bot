import asyncio
import shutil
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw
import edge_tts
from faster_whisper import WhisperModel

WIDTH, HEIGHT = 1080, 1920
FPS = 30
VOICE = "id-ID-ArdiNeural"
WHISPER_MODEL_SIZE = "base"

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

_WHISPER_MODEL_INSTANCE: WhisperModel | None = None


def get_whisper_model() -> WhisperModel:
    global _WHISPER_MODEL_INSTANCE
    if _WHISPER_MODEL_INSTANCE is None:
        _WHISPER_MODEL_INSTANCE = WhisperModel(
            WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
        )
    return _WHISPER_MODEL_INSTANCE


def check_system_dependencies() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Quality Gate Gagal: '{tool}' tidak ditemukan di PATH sistem.")


def validate_file(filepath: Path, min_bytes: int = 100) -> None:
    if not filepath.exists():
        raise FileNotFoundError(f"Quality Gate Gagal: File tidak ditemukan -> {filepath}")
    size = filepath.stat().st_size
    if size < min_bytes:
        raise ValueError(f"Quality Gate Gagal: Ukuran file terlalu kecil ({size} byte) -> {filepath}")


def get_media_duration(filepath: Path) -> float:
    validate_file(filepath)
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(filepath),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    duration = float(result.stdout.strip())
    if duration <= 0.1:
        raise ValueError(f"Quality Gate Gagal: Durasi media tidak valid ({duration}s) -> {filepath}")
    return duration


def has_valid_video_stream(filepath: Path) -> bool:
    if not filepath.exists() or filepath.stat().st_size < 512:
        return False
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_type,width,height",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(filepath),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = [line.strip() for line in result.stdout.strip().splitlines() if line.strip()]
        return len(lines) >= 3 and lines[0] == "video" and int(lines[1]) > 0 and int(lines[2]) > 0
    except Exception:
        return False


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    clean = hex_color.lstrip("#")
    if len(clean) != 6:
        return (15, 23, 42)
    return tuple(int(clean[i : i + 2], 16) for i in (0, 2, 4))


async def synthesize_tts_with_retry(text: str, output_audio: Path, retries: int = 3) -> float:
    for attempt in range(1, retries + 1):
        try:
            communicate = edge_tts.Communicate(text, VOICE, rate="+5%")
            await communicate.save(str(output_audio))
            return get_media_duration(output_audio)
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"TTS gagal setelah {retries} percobaan: {exc}") from exc
            await asyncio.sleep(1.5 * attempt)
    return 0.0


def extract_word_timestamps(
    model: WhisperModel,
    audio_path: Path,
    fallback_text: str,
    audio_duration: float,
) -> list[dict]:
    segments, _ = model.transcribe(
        str(audio_path),
        language="id",
        word_timestamps=True,
        vad_filter=True,
    )

    words_data = []
    for segment in segments:
        if segment.words:
            for w in segment.words:
                clean_word = w.word.strip()
                if clean_word:
                    words_data.append({
                        "word": clean_word.upper(),
                        "start": float(w.start),
                        "end": float(w.end),
                    })

    if not words_data:
        raw_words = [w.upper() for w in fallback_text.split() if w.strip()]
        step = audio_duration / max(len(raw_words), 1)
        for idx, word in enumerate(raw_words):
            words_data.append({
                "word": word,
                "start": round(idx * step, 3),
                "end": round((idx + 1) * step, 3),
            })

    return words_data


def format_ass_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        s += 1
        cs = 0
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_karaoke_ass(words_data: list[dict], ass_path: Path, words_per_chunk: int = 3) -> None:
    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Karaoke,Arial,74,&H00FFFFFF,&H00FFFFFF,&H00000000,&HB0000000,-1,0,0,0,100,100,0,0,1,6,3,2,80,80,340,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dialogue_lines = []

    for i in range(0, len(words_data), words_per_chunk):
        chunk = words_data[i : i + words_per_chunk]

        for active_idx, active_word in enumerate(chunk):
            event_start = active_word["start"]
            if active_idx + 1 < len(chunk):
                event_end = chunk[active_idx + 1]["start"]
            else:
                event_end = active_word["end"] + 0.08

            if event_end <= event_start:
                event_end = event_start + 0.08

            styled_tokens = []
            for j, item in enumerate(chunk):
                if j == active_idx:
                    styled_tokens.append(
                        f"{{\\c&H0015CCFA&\\fscx112\\fscy112}}{item['word']}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
                    )
                else:
                    styled_tokens.append(item["word"])

            line_text = " ".join(styled_tokens)
            dialogue_lines.append(
                f"Dialogue: 0,{format_ass_time(event_start)},{format_ass_time(event_end)},Karaoke,,0,0,0,,{line_text}"
            )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass_header + "\n".join(dialogue_lines) + "\n")

    validate_file(ass_path, min_bytes=50)


def create_gradient_fallback(scene: dict, output_image: Path) -> None:
    top_hex = scene.get("grad_top") or scene.get("bg_color") or "#0F172A"
    bot_hex = scene.get("grad_bottom") or "#1E293B"
    accent = scene.get("accent_color") or "#FACC15"

    top_rgb = hex_to_rgb(top_hex)
    bot_rgb = hex_to_rgb(bot_hex)

    img = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img)

    for y in range(HEIGHT):
        ratio = y / (HEIGHT - 1)
        r = int(top_rgb[0] + (bot_rgb[0] - top_rgb[0]) * ratio)
        g = int(top_rgb[1] + (bot_rgb[1] - top_rgb[1]) * ratio)
        b = int(top_rgb[2] + (bot_rgb[2] - top_rgb[2]) * ratio)
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

    draw.rectangle([140, 560, 940, 568], fill=accent)
    draw.rectangle([140, 1342, 940, 1350], fill=accent)

    img.save(output_image, format="PNG")
    validate_file(output_image, min_bytes=1024)


def resolve_scene_background(
    scene: dict,
    assets_dir: Path,
    fallback_png: Path,
) -> tuple[str, Path]:
    idx = scene["id"]
    candidates: list[Path] = []

    explicit = str(scene.get("media_path", "")).strip()
    if explicit:
        candidates.append(Path(explicit))

    for ext in (".mp4", ".mov", ".webm", ".jpg", ".jpeg", ".png", ".webp"):
        candidates.append(assets_dir / f"scene_{idx}{ext}")

    for candidate in candidates:
        suffix = candidate.suffix.lower()
        if suffix in VIDEO_EXTS and has_valid_video_stream(candidate):
            return "video", candidate
        if suffix in IMAGE_EXTS and has_valid_video_stream(candidate):
            return "image", candidate

    create_gradient_fallback(scene, fallback_png)
    return "image", fallback_png


def build_scene_clip_sync(
    bg_type: str,
    bg_path: Path,
    audio_path: Path,
    ass_path: Path,
    clip_path: Path,
    duration: float,
) -> float:
    target_duration = round(duration + 0.25, 3)
    total_frames = int(target_duration * FPS)
    escaped_ass = ass_path.resolve().as_posix().replace(":", "\\:")

    if bg_type == "video":
        vf_filter = (
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={WIDTH}:{HEIGHT},"
            f"fps={FPS},"
            f"eq=brightness=-0.15:contrast=1.05,"
            f"subtitles='{escaped_ass}',"
            f"format=yuv420p"
        )
        cmd = [
            "ffmpeg", "-y",
            "-stream_loop", "-1",
            "-i", str(bg_path),
            "-i", str(audio_path),
            "-vf", vf_filter,
            "-af", "apad=pad_dur=0.25",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "192k",
            "-t", str(target_duration),
            str(clip_path),
        ]
    else:
        vf_filter = (
            f"scale=2160:3840:force_original_aspect_ratio=increase,"
            f"crop=2160:3840,"
            f"zoompan=z='min(zoom+0.0008,1.08)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":d={total_frames}:s={WIDTH}x{HEIGHT}:fps={FPS},"
            f"eq=brightness=0.0:contrast=1.05:saturation=1.08,"
            f"subtitles='{escaped_ass}',"
            f"format=yuv420p"
        )
        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", str(bg_path),
            "-i", str(audio_path),
            "-vf", vf_filter,
            "-af", "apad=pad_dur=0.25",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "192k",
            "-t", str(target_duration),
            str(clip_path),
        ]

    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return get_media_duration(clip_path)


def assemble_final_video_sync(
    clip_paths: list[Path],
    job_dir: Path,
    expected_total_duration: float,
    bgm_path: Path | None = None,
) -> Path:
    concat_list = job_dir / "concat.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for clip in clip_paths:
            f.write(f"file '{clip.resolve()}'\n")

    merged_raw = job_dir / "merged_raw.mp4"
    final_output = job_dir / "final_output.mp4"

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            str(merged_raw),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    if bgm_path and bgm_path.exists() and bgm_path.stat().st_size > 1024:
        cmd_bgm = [
            "ffmpeg", "-y",
            "-i", str(merged_raw),
            "-stream_loop", "-1",
            "-i", str(bgm_path),
            "-filter_complex",
            "[1:a]volume=0.12[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            str(final_output),
        ]
        subprocess.run(cmd_bgm, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    else:
        shutil.copy2(merged_raw, final_output)

    final_duration = get_media_duration(final_output)
    drift = abs(final_duration - expected_total_duration)
    if drift > 0.6:
        raise RuntimeError(
            f"Quality Gate Gagal: Selisih durasi terlalu besar ({drift:.2f}s)."
        )

    return final_output


async def render_video_job(
    scenes_data: list[dict],
    job_dir: Path,
    bgm_path: Path | None = None,
) -> Path:
    if not scenes_data:
        raise ValueError("Quality Gate Gagal: Daftar segmen scenes_data kosong.")

    check_system_dependencies()
    job_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = job_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    whisper_model = await asyncio.to_thread(get_whisper_model)

    clip_paths: list[Path] = []
    expected_total_duration = 0.0

    for idx_fallback, scene in enumerate(scenes_data, start=1):
        scene_id = scene.get("id", idx_fallback)
        narration = str(scene.get("narration", "")).strip()
        if not narration:
            raise ValueError(f"Quality Gate Gagal: Narasi kosong pada segmen {scene_id}.")

        audio_file = job_dir / f"scene_{scene_id}.mp3"
        fallback_png = job_dir / f"fallback_{scene_id}.png"
        ass_file = job_dir / f"scene_{scene_id}.ass"
        clip_file = job_dir / f"scene_{scene_id}.mp4"

        audio_dur = await synthesize_tts_with_retry(narration, audio_file)

        word_timings = await asyncio.to_thread(
            extract_word_timestamps,
            whisper_model,
            audio_file,
            narration,
            audio_dur,
        )
        await asyncio.to_thread(generate_karaoke_ass, word_timings, ass_file, 3)

        bg_type, bg_path = await asyncio.to_thread(
            resolve_scene_background,
            scene,
            assets_dir,
            fallback_png,
        )

        clip_dur = await asyncio.to_thread(
            build_scene_clip_sync,
            bg_type,
            bg_path,
            audio_file,
            ass_file,
            clip_file,
            audio_dur,
        )

        clip_paths.append(clip_file)
        expected_total_duration += clip_dur

    final_video = await asyncio.to_thread(
        assemble_final_video_sync,
        clip_paths,
        job_dir,
        expected_total_duration,
        bgm_path,
    )
    return final_video
