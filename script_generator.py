import os
import re
import time
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

PRIMARY_MODEL = "gemini-3.5-flash-lite"
BACKUP_MODEL = "gemini-3.5-flash"


class ViralSegment(BaseModel):
    voice_text: str = Field(
        description="Teks sulih suara bahasa Indonesia percakapan santai (9-12 kata). Gunakan koma dan titik sebagai jeda napas alami. Eja istilah asing dan angka secara fonetik Indonesia."
    )
    screen_text: str = Field(
        description="Teks subtitle bersih di layar (9-12 kata) dengan ejaan normal."
    )
    top_badge: str = Field(
        description="2-3 kata HURUF KAPITAL singkat untuk lencana sorotan di atas layar (contoh: 'HAH MASA?!', 'BUKAN KEBETULAN', 'FAKTA ASLI', 'PLOT TWIST', 'TIM MANA KAMU?')."
    )
    pixabay_query: str = Field(
        description="2 kata kunci bahasa Inggris paling akurat dan umum untuk mencari stok video MP4 di Pixabay yang sesuai adegan ini (contoh: 'ballpoint pen', 'writing paper', 'airplane flight', 'coffee cup', 'human brain')."
    )
    ai_visual_prompt: str = Field(
        description="Deskripsi visual sinematik 8-12 kata bahasa Inggris yang menggambarkan objek dan aksi persis sesuai kalimat narasi segmen ini."
    )


class ViralStoryPlan(BaseModel):
    angle_type: Literal["everyday_hidden_design", "hidden_psychology", "butterfly_effect_history"]
    segments: list[ViralSegment]


class ContentIdeaItem(BaseModel):
    category: str = Field(
        description="Kategori singkat (contoh: 'Psikologi Sehari-hari', 'Desain Tersembunyi', 'Sejarah Unik')."
    )
    topic_command: str = Field(
        description="Judul topik spesifik dalam bahasa Indonesia untuk perintah /buat (10-16 kata, jelas dan memicu rasa penasaran)."
    )
    plot_twist_summary: str = Field(
        description="Bocoran singkat 1 kalimat plot twist utama yang bikin penonton bergumam 'Hah masa?!'."
    )


class ViralIdeaBatch(BaseModel):
    ideas: list[ContentIdeaItem]


def generate_scenes_data(
    seed_text: str,
    mode: Literal["topic", "quote"] = "topic",
    target_scenes: int = 12,
    retries: int = 3,
) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY kosong! Pastikan Secret GEMINI_API_KEY sudah diisi di GitHub Secrets dan dipanggil di render.yml."
        )

    producer_prompt = f"""
Kamu adalah Creative Director & Scriptwriter senior untuk kanal short-form vertikal 9:16 bernama 'HAH!' (gaya penceritaan cerdas dan mengalir seperti @poltek.id dan @tahukahanda22).

Buat naskah video berdurasi 45-55 detik yang membahas topik: '{seed_text}' (mode: {mode}), dipecah menjadi tepat {target_scenes} segmen pendek (masing-masing 9-12 kata agar klip video berganti cepat tiap 3-4 detik):

ATURAN NASKAH & LOGIKA CERITA:
1. 100% FOKUS PADA TOPIK '{seed_text}' dari detik pertama sampai detik terakhir. Dilarang melenceng ke topik lain.
2. Gunakan bahasa Indonesia lisan yang cerdas, santai, dan mengalir ('nggak', 'ternyata', 'padahal', 'soalnya', 'cuma', 'loh', 'gokilnya'). Dilarang memakai kata kaku ('Pertama', 'Kedua', 'Ketiga', 'Oleh karena itu', 'Kesimpulannya').
3. Alur 12 Segmen:
   - Segmen 1 (Hook Kontras): WAJIB dibuka dengan 'Hah masa?!' diikuti fakta mengejutkan atau kontras tajam tentang '{seed_text}'.
   - Segmen 2-4 (Situasi Nyata): Gambarkan hal yang sering dialami atau dilihat penonton sehari-hari terkait '{seed_text}'.
   - Segmen 5-9 (Fakta Inti & Plot Twist): Jelaskan alasan teknis, sejarah, atau psikologis sebenarnya di balik '{seed_text}' secara runtut dan mudah dibayangkan.
   - Segmen 10-11 (Dampak / Fakta Tambahan): Berikan fakta penguat yang bikin penonton makin takjub.
   - Segmen 12 (CTA Komentar 2 Kubu): Tutup dengan pertanyaan pilihan 2 kubu yang memancing diskusi di komentar.

ATURAN VISUAL & AUDIO:
- 'pixabay_query': 2 kata benda bahasa Inggris paling relevan dengan adegan segmen ini untuk pencarian stok video Pixabay (berbeda di setiap segmen).
- 'ai_visual_prompt': deskripsi adegan 8-12 kata bahasa Inggris yang menggambarkan objek dan situasi persis seperti isi narasi segmen ini.
- 'top_badge': 2-3 kata HURUF KAPITAL singkat untuk kartu sorotan di bagian atas layar.
- 'voice_text': atur tanda koma dan titik untuk jeda napas natural, eja kata asing/angka secara fonetik Indonesia.
- 'screen_text': tulis ejaan normal yang rapi untuk subtitle bawah layar.
"""

    client = genai.Client(api_key=api_key)
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        model_to_use = PRIMARY_MODEL if attempt <= 2 else BACKUP_MODEL
        try:
            response = client.models.generate_content(
                model=model_to_use,
                contents=producer_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ViralStoryPlan,
                    temperature=0.80,
                ),
            )
            if not response.text:
                raise ValueError(f"Respons kosong dari model {model_to_use}.")
            parsed = ViralStoryPlan.model_validate_json(response.text)
            if not parsed.segments:
                raise ValueError("Daftar segmen kosong.")

            print(f"[GEMINI OK] Model: {model_to_use} | Angle: {parsed.angle_type} | Segmen: {len(parsed.segments)}")
            return [
                {
                    "id": idx,
                    "narration": seg.voice_text.strip(),
                    "screen_text": seg.screen_text.strip(),
                    "top_badge": seg.top_badge.strip().upper(),
                    "pixabay_query": seg.pixabay_query.strip(),
                    "visual_prompt": seg.ai_visual_prompt.strip(),
                    "bg_color": "#0F172A",
                    "accent_color": "#FACC15",
                }
                for idx, seg in enumerate(parsed.segments, start=1)
            ]
        except Exception as exc:
            last_err = exc
            print(f"[PERINGATAN] Percobaan {attempt} ({model_to_use}) gagal: {exc}")
            if attempt < retries:
                time.sleep(3.0 * attempt)

    raise RuntimeError(f"Gagal menghasilkan naskah dari Gemini API setelah {retries}x percobaan: {last_err}")


def generate_viral_ideas(category_hint: str = "", count: int = 5) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY kosong di GitHub Secrets.")

    focus_clause = (
        f"fokus pada sub-niche atau tema: '{category_hint}'."
        if category_hint.strip()
        else "campur secara bervariasi antara psikologi sehari-hari, fungsi rahasia benda di sekitar kita, sejarah konyol yang berdampak besar, dan rahasia teknologi."
    )

    idea_prompt = f"""
Kamu adalah Creative Strategist untuk kanal short-form viral 'HAH!' (YouTube Shorts, TikTok, Reels).
Buatkan tepat {count} ide konten wawasan yang memicu reaksi spontan 'Hah masa?!', {focus_clause}

ATURAN WAJIB:
1. Hindari fakta klise yang sudah terlalu sering dibahas (jangan bahas jerapah, gurita 3 jantung, atau kelelawar).
2. Pilih hal yang dekat dengan kehidupan sehari-hari atau sejarah/sains yang punya plot twist mengejutkan.
3. Pada 'topic_command', tulis kalimat topik lengkap siap pakai (misal: 'Kenapa tombol snooze di alarm HP selalu disetel 9 menit dan bukan 10 menit').
4. Pada 'plot_twist_summary', jelaskan inti kejutannya dalam 1 kalimat ringkas.
"""

    client = genai.Client(api_key=api_key)
    for attempt in range(1, 4):
        model_to_use = PRIMARY_MODEL if attempt <= 2 else BACKUP_MODEL
        try:
            response = client.models.generate_content(
                model=model_to_use,
                contents=idea_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ViralIdeaBatch,
                    temperature=0.95,
                ),
            )
            if not response.text:
                raise ValueError("Respons ide kosong.")
            parsed = ViralIdeaBatch.model_validate_json(response.text)
            if parsed.ideas:
                return [item.model_dump() for item in parsed.ideas]
        except Exception as exc:
            print(f"[PERINGATAN] Generate ide percobaan {attempt} ({model_to_use}) gagal: {exc}")
            if attempt < 3:
                time.sleep(2.0 * attempt)

    raise RuntimeError("Gagal membuat daftar ide konten dari Gemini API.")
