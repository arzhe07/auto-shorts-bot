import asyncio
import html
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
    return re.sub(r"^/(buat|kutipan|ide|auto|capcut)\b\s*", "", raw_topic.strip(), flags=re.IGNORECASE).strip()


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
                        "caption": caption[:1020],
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

    # MODE 1: /ide -> Kirim 5 ide konten siap salin ke Telegram
    if raw_mode == "idea":
        print(f"[IDE] Mencari 5 ide konten viral | Filter: '{cleaned_input or 'Acak'}'")
        ideas = generate_viral_ideas(category_hint=cleaned_input, count=5)
        lines = [f"💡 <b>5 IDE KONTEN HAH! ({html.escape(cleaned_input.upper()) if cleaned_input else 'CAMPURAN'})</b>\n"]
        for i, item in enumerate(ideas, start=1):
            lines.append(
                f"<b>{i}. [{html.escape(item['category'])}]</b>\n"
                f"🤯 <i>{html.escape(item['plot_twist_summary'])}</i>\n"
                f"👉 Mode Full Otomatis:\n"
                f"<code>/buat {html.escape(item['topic_command'])}</code>\n"
                f"🎙️ Mode Isi Suara CapCut:\n"
                f"<code>/capcut {html.escape(item['topic_command'])}</code>\n"
            )
        send_telegram_message(bot_token, chat_id, "\n".join(lines))
        print("[SUKSES] Daftar 5 ide berhasil dikirim ke Telegram.")
        return

    # MODE 2: /auto -> Pilih 1 ide terbaik secara otomatis dan langsung render
    if raw_mode == "auto":
        print(f"[AUTO] Mode Autopilot aktif | Filter: '{cleaned_input or 'Acak'}'")
        ideas = generate_viral_ideas(category_hint=cleaned_input, count=1)
        topic = ideas[0]["topic_command"]
        mode = "topic"
        skip_tts = False
        try:
            send_telegram_message(
                bot_token,
                chat_id,
                f"🤖 <b>AUTOPILOT HAH! DIMULAI</b>\nTopik terpilih: <i>{html.escape(topic)}</i>\nSedang merender video...",
            )
        except Exception as exc:
            print(f"[INFO] Notifikasi awal dilewati: {exc}")
    elif raw_mode == "capcut":
        topic = cleaned_input or "Kenapa lubang kecil di tutup pulpen sengaja dibuat berongga"
        mode = "capcut"
        skip_tts = True
    else:
        topic = cleaned_input or "Rahasia kenapa tombol snooze alarm HP selalu disetel 9 menit dan bukan 10 menit"
        mode = "quote" if raw_mode == "quote" else "topic"
        skip_tts = False

    job_dir = Path("job_cloud")
    assets_dir = job_dir / "assets"

    print(f"[MULAI] Creative Producer HAH! | Mode: {mode.upper()} | Topik: {topic}")
    story_bundle = generate_scenes_data(seed_text=topic, mode=mode, target_scenes=12)
    scenes = story_bundle["scenes"]
    video_title = story_bundle["title"]
    video_desc = story_bundle["description"]
    video_tags = story_bundle["hashtags"]

    for scene in scenes:
        media_path = fetch_visual_for_scene(scene, assets_dir, prefer_ai_art=False)
        scene["media_path"] = str(media_path) if media_path else None

    try:
        bgm_file = ensure_bgm_available(Path("bgm.mp3"))
    except Exception as exc:
        print(f"[PERINGATAN] BGM gagal dibuat ({exc}), melanjutkan render tanpa musik latar.")
        bgm_file = None

    video_path = await render_video_job(
        scenes,
        job_dir,
        bgm_path=bgm_file,
        skip_tts=skip_tts,
    )

    mode_label = "SIAP ISI SUARA CAPCUT (TANPA VO)" if skip_tts else "FULL OTOMATIS"
    caption_text = (
        f"HAH! — {mode_label}\n\n"
        f"JUDUL:\n{video_title}\n\n"
        f"DESKRIPSI:\n{video_desc}\n\n"
        f"{video_tags}"
    )

    send_video_with_retry(bot_token, chat_id, video_path, caption_text, retries=3)

    # Kirim paket metadata terpisah (tap-to-copy) + naskah siap tempel CapCut
    meta_msg = (
        f"📋 <b>PAKET UPLOAD SIAP SALIN</b>\n\n"
        f"<b>1. Judul Video:</b>\n<code>{html.escape(video_title)}</code>\n\n"
        f"<b>2. Deskripsi:</b>\n<code>{html.escape(video_desc)}</code>\n\n"
        f"<b>3. Hashtag:</b>\n<code>{html.escape(video_tags)}</code>"
    )
    send_telegram_message(bot_token, chat_id, meta_msg)

    if skip_tts:
        script_lines = ["🎙️ <b>NASKAH SIAP TEMPEL KE TEXT-TO-SPEECH CAPCUT:</b>\n"]
        for s in scenes:
            script_lines.append(f"<b>Segmen {s['id']}:</b>\n<code>{html.escape(s['screen_text'])}</code>")
        send_telegram_message(bot_token, chat_id, "\n\n".join(script_lines))

    print("[SUKSES] Video dan paket metadata berhasil dikirim ke Telegram.")


if __name__ == "__main__":
    asyncio.run(main())
