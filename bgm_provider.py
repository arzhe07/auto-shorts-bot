import subprocess
from pathlib import Path

MIN_BGM_BYTES = 50 * 1024
MIN_BGM_DURATION_SEC = 25.0


def is_valid_audio_file(filepath: Path) -> bool:
    if not filepath.exists() or filepath.stat().st_size < MIN_BGM_BYTES:
        return False
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type:format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(filepath),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = [line.strip() for line in res.stdout.strip().splitlines() if line.strip()]
        has_audio = "audio" in lines
        durations = [float(x) for x in lines if x.replace(".", "", 1).isdigit()]
        return has_audio and bool(durations) and durations[0] >= MIN_BGM_DURATION_SEC
    except Exception:
        return False


def synthesize_offline_ambient_bgm(dest_path: Path, duration_sec: int = 45) -> bool:
    filter_complex = (
        f"sine=frequency=174.61:sample_rate=44100:duration={duration_sec}[f3];"
        f"sine=frequency=220.00:sample_rate=44100:duration={duration_sec}[a3];"
        f"sine=frequency=261.63:sample_rate=44100:duration={duration_sec}[c4];"
        f"sine=frequency=329.63:sample_rate=44100:duration={duration_sec}[e4];"
        f"sine=frequency=392.00:sample_rate=44100:duration={duration_sec}[g4];"
        f"[f3][a3][c4][e4][g4]amix=inputs=5:weights='1.0 0.8 0.7 0.6 0.4'[chord];"
        f"[chord]tremolo=f=0.18:d=0.45,"
        f"lowpass=f=680,"
        f"aecho=0.8:0.88:420:0.35,"
        f"afade=t=in:st=0:d=2.5,"
        f"afade=t=out:st={duration_sec - 3}:d=3.0,"
        f"volume=1.6[out]"
    )
    cmd = [
        "ffmpeg", "-y",
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-ac", "2",
        "-c:a", "libmp3lame",
        "-b:a", "128k",
        str(dest_path),
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return is_valid_audio_file(dest_path)
    except Exception:
        return False


def ensure_bgm_available(bgm_path: Path = Path("bgm.mp3")) -> Path | None:
    if is_valid_audio_file(bgm_path):
        return bgm_path
    if synthesize_offline_ambient_bgm(bgm_path, duration_sec=45):
        return bgm_path
    return None
