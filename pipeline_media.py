import asyncio
import os
import re
import subprocess
import time
import wave
from pathlib import Path
import edge_tts
from google import genai
from google.genai import types

GEMINI_TTS_MODELS = ["gemini-2.5-flash-preview-tts", "gemini-2.0-flash"]
DEFAULT_GEMINI_VOICE = "Puck"
FALLBACK_EDGE_VOICE = "id-ID-ArdiNeural"
WIDTH, HEIGHT, FPS = 1080, 1920, 30


def run_cmd(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Perintah gagal: {' '.join(cmd)}\nError: {res.stderr}")


def get_audio_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return max(1.5, float(res.stdout.strip()))


def estimate_reading_duration(text: str) -> float:
    # Estimasi durasi baca alami ~2.6 kata per detik + jeda transisi 0.35 detik
    words = [w for w in text.split() if w.strip()]
    return max(3.2, min(5.5, len(words) / 2.6 + 0.35))


def create_silent_mp3(duration: float, out_mp3: Path) -> None:
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-t",
            f"{duration:.3f}",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            str(out_mp3),
        ]
    )


def normalize_for_natural_tts(text: str) -> str:
    cleaned = re.sub(
        r"hah[!?,.\s]*masa\s*sih[!?,.\s]*",
        "Hah!!, ... ma-sa sih!?, ... ",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def save_gemini_audio_bytes(raw_bytes: bytes, mime_type: str, wav_path: Path) -> None:
    if raw_bytes[:4] == b"RIFF" or "wav" in mime_type.lower():
        wav_path.write_bytes(raw_bytes)
        return

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(raw_bytes)


def synthesize_gemini_tts_sync(
    text: str,
    mp3_path: Path,
    api_key: str,
    is_hook: bool = False,
    retries: int = 2,
) -> bool:
    spoken_text = normalize_for_natural_tts(text)
    voice_name = os.environ.get("GEMINI_VOICE_NAME", "").strip() or DEFAULT_GEMINI_VOICE

    style_note = (
        "Bacakan kalimat pembuka ini dalam bahasa Indonesia dengan suara pria dewasa yang ekspresif: "
        "ucapkan 'Hah!!' dengan kaget tajam, beri jeda sebentar, lalu ucapkan 'masa sih!?' dengan tempo lebih pelan, "
        "heran, dan penuh penekanan rasa penasaran sebelum melanjutkan kalimat berikutnya:"
        if is_hook
        else "Bacakan kalimat berikut dalam bahasa Indonesia dengan suara pria yang ramah, jernih, "
        "santai, dan mengalir alami dengan intonasi bercerita yang enak didengar:"
    )

    client = genai.Client(api_key=api_key)
    wav_temp = mp3_path.with_suffix(".wav")

    for model_name in GEMINI_TTS_MODELS:
        for attempt in range(1, retries + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=f"{style_note}\n\n\"{spoken_text}\"",
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=voice_name
                                )
                            )
                        ),
                    ),
                )
                audio_bytes = None
                mime_type = "audio/pcm"
                for cand in response.candidates or []:
                    for part in cand.content.parts or []:
                        if part.inline_data and part.inline_data.data:
                            audio_bytes = part.inline_data.data
                            mime_type = part.inline_data.mime_type or "audio/pcm"
                            break
                    if audio_bytes:
                        break

                if not audio_bytes or len(audio_bytes) < 1000:
                    raise ValueError(f"Audio inline_data kosong dari {model_name}.")

                save_gemini_audio_bytes(audio_bytes, mime_type, wav_temp)
                run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(wav_temp),
                        "-c:a",
                        "libmp3lame",
                        "-b:a",
                        "192k",
                        str(mp3_path),
                    ]
                )
                if wav_temp.exists():
                    wav_temp.unlink()

                if mp3_path.exists() and mp3_path.stat().st_size > 1000:
                    print(f"[GEMINI VOICE OK] Model: {model_name} | Suara: {voice_name}")
                    return True
            except Exception as exc:
                print(f"[PERINGATAN] Gemini Voice ({model_name} / {voice_name}) percobaan {attempt} gagal: {exc}")
                if wav_temp.exists():
                    wav_temp.unlink()
                if attempt < retries:
                    time.sleep(1.5 * attempt)

    print("[FALLBACK] Beralih ke cadangan Edge-TTS karena Gemini Voice gagal di semua model.")
    return False


async def synthesize_edge_fallback(
    text: str,
    audio_path: Path,
    vtt_path: Path,
    voice: str = FALLBACK_EDGE_VOICE,
    rate: str = "+4%",
    pitch: str = "+0Hz",
    retries: int = 3,
) -> None:
    spoken_text = normalize_for_natural_tts(text)
    for attempt in range(1, retries + 1):
        try:
            communicate = edge_tts.Communicate(
                spoken_text,
                voice=voice,
                rate=rate,
                pitch=pitch,
            )
            submaker = edge_tts.SubMaker()
            with open(audio_path, "wb") as audio_file:
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_file.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        submaker.feed(chunk)
            vtt_path.write_text(submaker.get_srt(), encoding="utf-8")
            if audio_path.exists() and audio_path.stat().st_size > 1000:
                return
            raise RuntimeError("File audio Edge-TTS kosong.")
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Gagal membuat audio TTS: {exc}") from exc
            await asyncio.sleep(1.5 * attempt)


def add_natural_breath_pause(raw_mp3: Path, padded_mp3: Path, pause_sec: float = 0.09) -> None:
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_mp3),
            "-af",
            f"apad=pad_dur={pause_sec:.2f}",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(padded_mp3),
        ]
    )


def parse_srt_timestamp(ts: str) -> float:
    h, m, s_ms = ts.strip().split(":")
    s, ms = s_ms.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def extract_word_timestamps(
    srt_path: Path,
    fallback_text: str,
    spoken_duration: float,
) -> list[dict]:
    words_data: list[dict] = []
    if srt_path.exists():
        raw = srt_path.read_text(encoding="utf-8", errors="ignore").strip()
        blocks = re.split(r"\n\s*\n", raw)
        for blk in blocks:
            lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            if len(lines) >= 3 and "-->" in lines[1]:
                start_str, end_str = lines[1].split("-->")
                start_t = parse_srt_timestamp(start_str)
                end_t = max(start_t + 0.08, parse_srt_timestamp(end_str))
                word_txt = " ".join(lines[2:]).strip()
                if word_txt:
                    words_data.append({"word": word_txt, "start": start_t, "end": end_t})

    screen_words = [w for w in fallback_text.split() if w.strip()]
    if not screen_words:
        return []

    if len(words_data) == len(screen_words):
        for idx, sw in enumerate(screen_words):
            words_data[idx]["word"] = sw
        return words_data

    weights = [max(2, len(re.sub(r"[^\w]", "", w))) for w in screen_words]
    total_weight = sum(weights)
    cursor = 0.0
    timed: list[dict] = []
    for w, wt in zip(screen_words, weights):
        seg_len = spoken_duration * (wt / total_weight)
        timed.append({"word": w, "start": cursor, "end": cursor + seg_len})
        cursor += seg_len
    return timed


def format_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h = cs_total // 360000
    rem = cs_total % 360000
    m = rem // 6000
    rem %= 6000
    s = rem // 100
    cs = rem % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_layered_ass(
    word_timings: list[dict],
    badge_segments: list[dict],
    ass_path: Path,
) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: PoltekBox,Arial,62,&H00FFFFFF,&H00FFFFFF,&H5518181B,&H7518181B,-1,0,0,0,100,100,0,0,4,16,0,2,80,80,330,1
Style: TopBadge,Arial,44,&H00111827,&H00111827,&H0015CCFA,&HFF15CCFA,-1,0,0,0,100,100,2,0,4,18,0,8,80,80,220,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []

    for bseg in badge_segments:
        badge_txt = bseg["badge"].replace("{", "").replace("}", "").strip()
        if badge_txt:
            events.append(
                f"Dialogue: 1,{format_ass_time(bseg['start'])},{format_ass_time(bseg['end'])},TopBadge,,0,0,0,,{badge_txt}"
            )

    chunk_size = 3
    for i in range(0, len(word_timings), chunk_size):
        chunk = word_timings[i : i + chunk_size]
        for active_idx, active_word in enumerate(chunk):
            seg_start = active_word["start"]
            seg_end = (
                chunk[active_idx + 1]["start"]
                if active_idx + 1 < len(chunk)
                else active_word["end"]
            )
            if seg_end <= seg_start:
                seg_end = seg_start + 0.08

            styled_parts: list[str] = []
            for j, item in enumerate(chunk):
                clean_w = item["word"].replace("{", "").replace("}", "")
                if j == active_idx:
                    styled_parts.append(r"{\c&H0015CCFA&\fscx106\fscy106}" + clean_w + r"{\r}")
                else:
                    styled_parts.append(clean_w)

            line_text = " ".join(styled_parts)
            events.append(
                f"Dialogue: 0,{format_ass_time(seg_start)},{format_ass_time(seg_end)},PoltekBox,,0,0,0,,{line_text}"
            )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def build_scene_clip_sync(
    media_path: Path | None,
    duration: float,
    out_mp4: Path,
    bg_hex: str = "#0F172A",
    scene_index: int = 1,
) -> None:
    dur_str = f"{duration:.3f}"
    cinematic_grade = "eq=brightness=-0.02:contrast=1.12:saturation=1.16,vignette=PI/4.5,format=yuv420p"

    if media_path and media_path.exists():
        ext = media_path.suffix.lower()
        if ext in (".mp4", ".mov", ".webm", ".mkv"):
            vf = (
                f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
                f"crop={WIDTH}:{HEIGHT},fps={FPS},"
                f"{cinematic_grade}"
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(media_path),
                "-t",
                dur_str,
                "-vf",
                vf,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                str(out_mp4),
            ]
            run_cmd(cmd)
            return
        else:
            frames = max(45, int(round(duration * FPS)))
            mode_cam = scene_index % 4
            if mode_cam == 1:
                zoom_expr = "if(lte(on,6),1.0+0.015*on,min(zoom+0.0008,1.18))"
                x_expr = "iw/2-(iw/zoom/2)"
                y_expr = "ih/2-(ih/zoom/2)"
            elif mode_cam == 2:
                zoom_expr = "1.15"
                x_expr = f"(iw-iw/zoom)*(on/{frames})"
                y_expr = "ih/2-(ih/zoom/2)"
            elif mode_cam == 3:
                zoom_expr = "1.15"
                x_expr = f"(iw-iw/zoom)*(1-on/{frames})"
                y_expr = "ih/2-(ih/zoom/2)"
            else:
                zoom_expr = "if(eq(on,1),1.18,max(zoom-0.0012,1.02))"
                x_expr = "iw/2-(iw/zoom/2)"
                y_expr = "ih/2-(ih/zoom/2)"

            vf = (
                f"scale=1620:2880:force_original_aspect_ratio=increase,"
                f"crop=1620:2880,"
                f"zoompan=z='{zoom_expr}':d={frames}:x='{x_expr}':y='{y_expr}':s={WIDTH}x{HEIGHT}:fps={FPS},"
                f"{cinematic_grade}"
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(media_path),
                "-t",
                dur_str,
                "-vf",
                vf,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                str(out_mp4),
            ]
            run_cmd(cmd)
            return

    hex_clean = bg_hex.lstrip("#")
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x{hex_clean}:s={WIDTH}x{HEIGHT}:r={FPS}:d={dur_str}",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        str(out_mp4),
    ]
    run_cmd(cmd)


async def render_video_job(
    scenes: list[dict],
    work_dir: Path,
    bgm_path: Path | None = None,
    skip_tts: bool = False,
) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    clip_paths: list[Path] = []
    audio_paths: list[Path] = []
    all_word_timings: list[dict] = []
    badge_segments: list[dict] = []
    running_offset = 0.0

    for idx, scene in enumerate(scenes, start=1):
        voice_text = scene["narration"]
        display_text = scene.get("screen_text") or voice_text
        top_badge = scene.get("top_badge") or ("HAH!!, MASA SIH!?" if idx == 1 else "FAKTA UNIK")
        raw_media = scene.get("media_path")
        media_path = Path(raw_media) if raw_media else None
        bg_color = scene.get("bg_color", "#0F172A")

        raw_audio = work_dir / f"voice_raw_{idx}.mp3"
        audio_file = work_dir / f"voice_{idx}.mp3"
        srt_file = work_dir / f"voice_{idx}.srt"
        clip_file = work_dir / f"clip_{idx}.mp4"

        if skip_tts:
            # Mode CapCut: buat trek audio hening presisi sesuai durasi baca kalimat
            est_dur = estimate_reading_duration(display_text)
            await asyncio.to_thread(create_silent_mp3, est_dur, audio_file)
            spoken_dur = est_dur
            total_dur = est_dur
        else:
            used_gemini_tts = False
            if gemini_key:
                used_gemini_tts = await asyncio.to_thread(
                    synthesize_gemini_tts_sync,
                    voice_text,
                    raw_audio,
                    gemini_key,
                    idx == 1,
                )

            if not used_gemini_tts:
                scene_rate = "-2%" if idx == 1 else "+5%"
                scene_pitch = "+2Hz" if idx == 1 else "+0Hz"
                await synthesize_edge_fallback(
                    voice_text,
                    raw_audio,
                    srt_file,
                    rate=scene_rate,
                    pitch=scene_pitch,
                )

            spoken_dur = get_audio_duration(raw_audio)
            await asyncio.to_thread(add_natural_breath_pause, raw_audio, audio_file, 0.09)
            total_dur = get_audio_duration(audio_file)

        badge_segments.append(
            {
                "badge": top_badge,
                "start": running_offset,
                "end": running_offset + total_dur,
            }
        )

        word_timings = extract_word_timestamps(srt_file, display_text, spoken_dur)
        for wt in word_timings:
            all_word_timings.append(
                {
                    "word": wt["word"],
                    "start": wt["start"] + running_offset,
                    "end": wt["end"] + running_offset,
                }
            )
        running_offset += total_dur

        await asyncio.to_thread(
            build_scene_clip_sync,
            media_path,
            total_dur,
            clip_file,
            bg_color,
            idx,
        )
        clip_paths.append(clip_file)
        audio_paths.append(audio_file)

    video_list_txt = work_dir / "video_list.txt"
    video_list_txt.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in clip_paths) + "\n",
        encoding="utf-8",
    )
    concat_video = work_dir / "concat_video.mp4"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(video_list_txt),
            "-c",
            "copy",
            str(concat_video),
        ]
    )

    audio_list_txt = work_dir / "audio_list.txt"
    audio_list_txt.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in audio_paths) + "\n",
        encoding="utf-8",
    )
    concat_voice = work_dir / "concat_voice.mp3"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(audio_list_txt),
            "-c",
            "copy",
            str(concat_voice),
        ]
    )

    ass_path = work_dir / "subtitles.ass"
    generate_layered_ass(all_word_timings, badge_segments, ass_path)

    final_mp4 = work_dir / "final_shorts.mp4"
    ass_escaped = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")
    total_video_sec = max(1.0, running_offset)

    progress_overlay = (
        f"[0:v]ass='{ass_escaped}'[v_sub];"
        f"color=c=#FACC15:s={WIDTH}x12:r={FPS}:d={total_video_sec:.3f}[bar];"
        f"[v_sub][bar]overlay=x='-W+(W*t/{total_video_sec:.3f})':y=0:shortest=1[v]"
    )

    if bgm_path and bgm_path.exists():
        if skip_tts:
            # Mode CapCut: BGM diputar bersih pada volume lembut (18%) tanpa ducking
            filter_complex = (
                f"{progress_overlay};"
                f"[2:a]volume=0.18[a]"
            )
        else:
            filter_complex = (
                f"{progress_overlay};"
                f"[1:a]highpass=f=85,equalizer=f=3000:t=q:w=1.5:g=2.0,acompressor=threshold=-18dB:ratio=2.5:attack=15:release=180,asplit=2[voice_main][voice_sc];"
                f"[2:a]volume=0.22[bgm_raw];"
                f"[bgm_raw][voice_sc]sidechaincompress=threshold=0.03:ratio=5:attack=40:release=350[bgm_ducked];"
                f"[voice_main][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[a]"
            )
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(concat_video),
                "-i",
                str(concat_voice),
                "-stream_loop",
                "-1",
                "-i",
                str(bgm_path),
                "-filter_complex",
                filter_complex,
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "22",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                str(final_mp4),
            ]
        )
    else:
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(concat_video),
                "-i",
                str(concat_voice),
                "-filter_complex",
                progress_overlay,
                "-map",
                "[v]",
                "-map",
                "1:a",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "22",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                str(final_mp4),
            ]
        )

    return final_mp4
