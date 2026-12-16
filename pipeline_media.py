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


def normalize_for_natural_tts(text: str) -> str:
    cleaned = re.sub(r"\.{2,}", ", ", text)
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
        "Bacakan kalimat berikut dalam bahasa Indonesia dengan gaya bicara pria dewasa yang hangat, "
        "ekspresif, heran, dan komunikatif seperti sedang menjelaskan fakta menarik secara langsung:"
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
