import asyncio
import os
import re
import time
from pathlib import Path
import requests

from script_generator import generate_scenes_data, generate_viral_ideas
from media_fetcher import fetch_visual_for_scene
from bgm_provider import ensure_bgm_available
from pipeline_media import render_video_job


def clean_topic_input(raw_topic: str) -> str:
    return re.sub(r"^/(buat|kutipan|ide|auto)\b\s*", "", raw_topic.strip(), flags=re.IGNORECASE).strip()


def send_telegram_message(bot_token: str, chat_id: str, text: str, retries: int = 3) -> None:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                },
                timeout=30,
            )
            if resp.ok:
                return
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
        except Exception as exc:
            print(f"[PERINGATAN] Kirim pesan Telegram percobaan {attempt} gagal: {exc}")
            if attempt == retries:
                raise RuntimeError(f"Gagal mengirim pesan Telegram setelah {retries}x percobaan: {exc}") from exc
            time.sleep(2.5 * attempt)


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
            print(f"[PERINGATAN] Pengiriman video Telegram percobaan {attempt} gagal: {exc}")
            if attempt == retries:
                raise RuntimeError(f"Gagal mengirim video ke Telegram setelah {retries}x percobaan: {exc}") from exc
            time.sleep(3.5 * attempt)


async def main() -> None:
    raw_topic = os.environ.get("VIDEO_TOPIC", "")
    cleaned_input = clean_topic_input(raw_topic)
    raw_mode = os.environ.get("VIDEO_MODE", "topic").strip().lower()

    chat_id = os.environ["TELEGRAM_CHAT_ID"].strip()
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"].strip()

    if raw_mode == "idea":
        print(f"[IDE] Mencari 5 ide konten viral | Filter: '{cleaned_input or 'Acak'}'")
        ideas = generate_viral_ideas(category_hint=cleaned_input, count=5)
        lines = [f"💡 <b>5 IDE KONTEN HAH! ({cleaned_input.upper() if cleaned_input else 'CAMPURAN'})</b>\n"]
        for i, item in enumerate(ideas, start=1):
            lines.append(
                f"<b>{i}. [{item['category']}]</b>\n"
                f"🤯 <i>{item['plot_twist_summary']}</i>\n"
                f"👉 Ketuk untuk salin perintah:\n"
                f"<code>/buat {item['topic_command']}</code>\n"
            )
        send_telegram_message(bot_token, chat_id, "\n".join(lines))
        print("[SUKSES] Daftar 5 ide berhasil dikirim ke Telegram.")
        return

    if raw_mode == "auto":
        print(f"[AUTO] Mode Autopilot aktif | Filter: '{cleaned_input or 'Acak'}'")
        ideas = generate_viral_ideas(category_hint=cleaned_input, count=1)
        topic = ideas[0]["topic_command"]
        mode = "topic"
        try:
            send_telegram_message(
                bot_token,
                chat_id,
                f"🤖 <b>AUTOPILOT HAH! DIMULAI</b>\nTopik terpilih: <i>{topic}</i>\nSedang merender video (±1 menit)...",
            )
        except Exception as exc:
            print(f"[INFO] Notifikasi awal dilewati karena koneksi reset: {exc}")
    else:
        topic = cleaned_input or "Rahasia kenapa tombol snooze alarm HP selalu disetel 9 menit dan bukan 10 menit"
        mode = "quote" if raw_mode == "quote" else "topic"

    job_dir = Path("job_cloud")
    assets_dir = job_dir / "assets"

    print(f"[MULAI] Creative Producer HAH! | Mode: {mode.upper()} | Topik: {topic}")
    scenes = generate_scenes_data(seed_text=topic, mode=mode, target_scenes=12)

    for scene in scenes:
        media_path = fetch_visual_for_scene(scene, assets_dir, prefer_ai_art=False)
        scene["media_path"] = str(media_path) if media_path else None

    try:
        bgm_file = ensure_bgm_available(Path("bgm.mp3"))
    except Exception as exc:
        print(f"[PERINGATAN] BGM gagal diunduh ({exc}), melanjutkan render tanpa musik latar.")
        bgm_file = None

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
