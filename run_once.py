import asyncio
import os
from pathlib import Path
import requests

from script_generator import generate_scenes_data
from media_fetcher import fetch_visual_for_scene
from bgm_provider import ensure_bgm_available
from pipeline_media import render_video_job


async def main() -> None:
    topic = os.environ.get("VIDEO_TOPIC", "Fakta unik teknologi hari ini").strip()
    raw_mode = os.environ.get("VIDEO_MODE", "topic").strip().lower()
    mode = raw_mode if raw_mode in ("topic", "quote") else "topic"

    chat_id = os.environ["TELEGRAM_CHAT_ID"].strip()
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    job_dir = Path("job_cloud")

    print(f"[MULAI] Mode: {mode.upper()} | Masukan: {topic}")

    scenes = generate_scenes_data(seed_text=topic, mode=mode, target_scenes=10)

    for scene in scenes:
        downloaded = fetch_visual_for_scene(
            scene=scene,
            output_dir=job_dir / "assets",
            prefer_ai_art=True,
        )
        if downloaded:
            scene["media_path"] = str(downloaded)

    bgm_file = ensure_bgm_available(Path("bgm.mp3"))
    video_path = await render_video_job(scenes, job_dir, bgm_path=bgm_file)

    mode_label = "Kutipan & Refleksi" if mode == "quote" else "Fakta & Edukasi"
    caption_text = (
        f"Video 9:16 Selesai ({mode_label})\n"
        f"Topik: {topic}\n\n"
        f"Catatan: Audio dan visual dibuat otomatis menggunakan AI."
    )

    with open(video_path, "rb") as video_file:
        resp = requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendVideo",
            data={
                "chat_id": chat_id,
                "caption": caption_text,
                "supports_streaming": "true",
                "width": "1080",
                "height": "1920",
            },
            files={"video": video_file},
            timeout=120,
        )

    if not resp.ok:
        raise RuntimeError(
            f"Gagal mengirim video ke Telegram (HTTP {resp.status_code}): {resp.text}"
        )

    print("[SUKSES] Video berhasil dikirim ke Telegram.")


if __name__ == "__main__":
    asyncio.run(main())
