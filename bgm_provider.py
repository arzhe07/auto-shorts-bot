import subprocess
from pathlib import Path


def ensure_bgm_available(bgm_path: Path = Path("bgm.mp3")) -> Path:
    if bgm_path.exists() and bgm_path.stat().st_size > 20_000:
        return bgm_path

    # Menghasilkan ambient documentary pad lembut (nada dasar D minor hangat + filter lowpass)
    # sehingga tidak bertabrakan dengan frekuensi vokal narator
    filter_graph = (
        "aevalsrc="
        "0.22*sin(2*PI*146.83*t)+0.16*sin(2*PI*220.00*t)+0.14*sin(2*PI*261.63*t)+"
        "0.12*sin(2*PI*329.63*t)*(0.65+0.35*sin(2*PI*0.25*t))"
        ":s=44100:d=75,"
        "lowpass=f=650,"
        "afade=t=in:st=0:d=2,"
        "afade=t=out:st=72:d=3[bgm]"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-filter_complex",
        filter_graph,
        "-map",
        "[bgm]",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        str(bgm_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return bgm_path
