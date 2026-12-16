import subprocess
from pathlib import Path


def ensure_bgm_available(bgm_path: Path) -> Path | None:
    if bgm_path.exists() and bgm_path.stat().st_size > 10_000:
        return bgm_path

    # Buat ambient pad halus secara lokal via FFmpeg (0 KB internet, 100% bebas hak cipta & anti ConnectionReset)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "anoisesrc=d=65:c=pink:r=44100:a=0.04",
        "-af",
        "lowpass=f=280,highpass=f=60,aecho=0.8:0.88:60:0.4",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        str(bgm_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and bgm_path.exists():
        return bgm_path
    return None
