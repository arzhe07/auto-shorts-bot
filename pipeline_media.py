import asyncio
import re
import subprocess
from pathlib import Path
import edge_tts

VOICE = "id-ID-GadisNeural"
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


def normalize_for_natural_tts(text: str) -> str:
    # Mengubah elipsis menjadi tanda koma agar jeda napas terdengar organik
    cleaned = re.sub(r"\.{2,}", ", ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


async def synthesize_tts_with_retry(
    text: str,
    audio_path: Path,
    vtt_path: Path,
    voice: str = VOICE,
    rate: str = "+15%",
    pitch: str = "-2Hz",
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
            raise RuntimeError("File audio TTS terlalu kecil atau kosong.")
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Gagal membuat audio TTS: {exc}") from exc
            await asyncio.sleep(1.5 * attempt)


def add_natural_breath_pause(raw_mp3: Path, padded_mp3: Path, pause_sec: float = 0.06) -> None:
    # Menambahkan jeda hening 0.25 detik di akhir kalimat ala narator @poltek.id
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

    step = spoken_duration / len(screen_words)
    return [
        {
            "word": w,
            "start": i * step,
            "end": (i + 1) * step,
        }
        for i, w in enumerate(screen_words)
    ]


def format_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h = cs_total // 360000
    rem = cs_total % 360000
    m = rem // 6000
    rem %= 6000
    s = rem // 100
    cs = rem % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_karaoke_ass(word_timings: list[dict], ass_path: Path) -> None:
    # Gaya @poltek.id: Kotak latar gelap semi-transparan (BorderStyle=4), huruf Sentence Case tebal putih + sorotan kuning emas
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: PoltekBox,Arial,62,&H00FFFFFF,&H00FFFFFF,&H5518181B,&H7018181B,-1,0,0,0,100,100,0,0,4,16,0,2,80,80,330,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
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
                    styled_parts.append(r"{\c&H0015CCFA&}" + clean_w + r"{\r}")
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
    if media_path and media_path.exists():
        ext = media_path.suffix.lower()
        if ext in (".mp4", ".mov", ".webm", ".mkv"):
            vf = (
                f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
                f"crop={WIDTH}:{HEIGHT},fps={FPS},"
                f"eq=brightness=0.0:contrast=1.05:saturation=1.08,format=yuv420p"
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
            zoom_expr = (
                "min(zoom+0.0009,1.14)"
                if scene_index % 2 == 1
                else "if(eq(on,1),1.14,max(zoom-0.0009,1.0))"
            )
            vf = (
                f"scale=1620:2880:force_original_aspect_ratio=increase,"
                f"crop=1620:2880,"
                f"zoompan=z='{zoom_expr}':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={WIDTH}x{HEIGHT}:fps={FPS},"
                f"eq=brightness=0.0:contrast=1.05:saturation=1.08,format=yuv420p"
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
) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: list[Path] = []
    audio_paths: list[Path] = []
    all_word_timings: list[dict] = []
    running_offset = 0.0

    for idx, scene in enumerate(scenes, start=1):
        voice_text = scene["narration"]
        display_text = scene.get("screen_text") or voice_text
        raw_media = scene.get("media_path")
        media_path = Path(raw_media) if raw_media else None
        bg_color = scene.get("bg_color", "#0F172A")

        raw_audio = work_dir / f"voice_raw_{idx}.mp3"
        audio_file = work_dir / f"voice_{idx}.mp3"
        srt_file = work_dir / f"voice_{idx}.srt"
        clip_file = work_dir / f"clip_{idx}.mp4"

        # Tempo natural +0% seperti bercerita santai di @poltek.id
        scene_rate = "+2%" if idx == 1 else "-1%"
        scene_pitch = "+1Hz" if idx == 1 else "+0Hz"

        await synthesize_tts_with_retry(
            voice_text,
            raw_audio,
            srt_file,
            rate=scene_rate,
            pitch=scene_pitch,
        )
        spoken_dur = get_audio_duration(raw_audio)
        await asyncio.to_thread(add_natural_breath_pause, raw_audio, audio_file, 0.25)
        total_dur = get_audio_duration(audio_file)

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
    generate_karaoke_ass(all_word_timings, ass_path)

    final_mp4 = work_dir / "final_shorts.mp4"
    ass_escaped = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")

    if bgm_path and bgm_path.exists():
        filter_complex = (
            f"[0:v]ass='{ass_escaped}'[v];"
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
                "-vf",
                f"ass='{ass_escaped}'",
                "-map",
                "0:v",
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
