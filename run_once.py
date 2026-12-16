import asyncio
import os
import re
import time
from pathlib import Path
import requests

from script_generator import generate_scenes_data
from media_fetcher import fetch_visual_for_scene
from bgm_provider import ensure_bgm_available
from pipeline_media import render_video_job


def clean_topic_input(raw_topic: str) -> str:
    cleaned = re.sub(r"^/(buat|kutipan)\b\s*", "", raw_topic.strip(), flags=re.IGNORECASE).strip()
    if not cleaned:
        return "Rahasia kenapa tentara Romawi kuno dibayar pakai garam hingga melahirkan kata salary"
    return cleaned


def send_video_with_retry(
    bot_token: str,
    chat_id: str,
    video_path: Path,
    caption: str,
    retries: int = 3,
) -> None:
    url = f"https://api.telegram.org/bot{bot_token}/sendVideo"
    for attempt in range(1, retries + 1):
        try:
            with open(video_path, "rb") as video_file:
                resp = requests.post(
                    url,
                    data={
                        "chat_id": chat_id,
                        "caption": caption,
                        "supports_streaming": "true",
                        "width": "1080",
                        "height": "1920",
                    },
                    files={"video": (video_path.name, video_file, "video/mp4")},
                    timeout=180,
                )
            if resp.ok:
                return
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
        except Exception as exc:
            print(f"[PERINGATAN] Pengiriman Telegram percobaan {attempt} gagal: {exc}")
            if attempt == retries:
                raise RuntimeError(f"Gagal mengirim video ke Telegram setelah {retries}x percobaan: {exc}") from exc
            time.sleep(3.0 * attempt)


async def main() -> None:
    raw_topic = os.environ.get("VIDEO_TOPIC", "")
    topic = clean_topic_input(raw_topic)
    raw_mode = os.environ.get("VIDEO_MODE", "topic").strip().lower()
    mode = raw_mode if raw_mode in ("topic", "quote") else "topic"

    chat_id = os.environ["TELEGRAM_CHAT_ID"].strip()
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    job_dir = Path("job_cloud")
    assets_dir = job_dir / "assets"

    print(f"[MULAI] Creative Producer HAH! | Mode: {mode.upper()} | Topik: {topic}")

    scenes = generate_scenes_data(seed_text=topic, mode=mode, target_scenes=12)

    for scene in scenes:
        media_path = fetch_visual_for_scene(scene, assets_dir, prefer_ai_art=False)
        scene["media_path"] = str(media_path) if media_path else None

    bgm_file = ensure_bgm_available(Path("bgm.mp3"))
    video_path = await render_video_job(scenes, job_dir, bgm_path=bgm_file)

    caption_text = (
        f"HAH! — Wawasan Baru Selesai\n"
        f"Topik: {topic}\n\n"
        f"Catatan: Audio dan komposisi visual dibuat otomatis menggunakan AI."
    )

    send_video_with_retry(bot_token, chat_id, video_path, caption_text, retries=3)
    print("[SUKSES] Video dokumenter HAH! berhasil dikirim ke Telegram.")


if __name__ == "__main__":
    asyncio.run(main())
