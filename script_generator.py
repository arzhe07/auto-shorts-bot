import os
import re
import time
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI_MODEL = "gemini-2.5-flash"


class NaturalSegment(BaseModel):
    voice_text: str = Field(
        description="Teks khusus sulih suara TTS (10-14 kata) dengan gaya ngobrol santai anak muda Indonesia. Gunakan koma dan titik untuk jeda napas alami. Tulis ejaan fonetik untuk kata asing/angka."
    )
    screen_text: str = Field(
        description="Teks subtitle bersih di layar (10-14 kata) dengan ejaan normal."
    )
    top_badge: str = Field(
        description="Teks lencana singkat 2-3 kata HURUF KAPITAL untuk kartu sorotan di bagian atas layar (contoh: 'HAH MASA?!', 'TRIK SUPERMARKET', 'PSIKOLOGI BELANJA', 'PLOT TWIST', 'TIM MANA KAMU?')."
    )
    visual_prompt: str = Field(
        description="Deskripsi visual adegan spesifik dalam bahasa Inggris (8-12 kata) yang menggambarkan objek dan aksi persis seperti isi kalimat narasi di segmen ini (contoh: 'bright modern supermarket aisle with milk and eggs in far corner')."
    )


class NaturalStoryPlan(BaseModel):
    angle_type: Literal["everyday_hidden_design", "hidden_psychology", "butterfly_effect_history"]
    segments: list[NaturalSegment]


def generate_offline_fallback(
    seed_text: str,
    mode: Literal["topic", "quote"] = "topic",
) -> list[dict]:
    clean_text = re.sub(r"\s+", " ", seed_text).strip()
    raw_segments = [
        (
            f"Hah masa?! Soal {clean_text} ini, ternyata ada trik tersembunyi yang jarang banget kita sadari.",
            f"Hah masa?! Soal {clean_text} ini, ternyata ada trik tersembunyi yang jarang banget kita sadari.",
            "HAH MASA?!",
            f"cinematic close up scene illustrating {clean_text}, dramatic lighting",
        ),
        (
            "Selama ini kita ngiranya ya penataan biasa aja, padahal semuanya sudah diperhitungkan matang.",
            "Selama ini kita ngiranya ya penataan biasa aja, padahal semuanya sudah diperhitungkan matang.",
            "BUKAN KEBETULAN",
            f"architectural layout and psychology design behind {clean_text}, editorial style",
        ),
        (
            "Jadi ceritanya gini, otak kita secara otomatis mengikuti alur visual yang sengaja diarahkan.",
            "Jadi ceritanya gini, otak kita secara otomatis mengikuti alur visual yang sengaja diarahkan.",
            "TRIK PSIKOLOGI",
            f"person looking surprised discovering hidden secret about {clean_text}, warm cinematic",
        ),
        (
            "Kalau kamu sendiri, tim yang belanja sesuai catatan atau tim yang gampang kalap lihat promo?",
            "Kalau kamu sendiri, tim yang belanja sesuai catatan atau tim yang gampang kalap lihat promo?",
            "TIM MANA KAMU?",
            f"decision choice between two paths for {clean_text}, modern illustration",
        ),
    ]
    return [
        {
            "id": idx,
            "narration": item[0],
            "screen_text": item[1],
            "top_badge": item[2],
            "visual_prompt": item[3],
            "bg_color": "#0F172A",
            "accent_color": "#FACC15",
        }
        for idx, item in enumerate(raw_segments, start=1)
    ]


def generate_scenes_data(
    seed_text: str,
    mode: Literal["topic", "quote"] = "topic",
    target_scenes: int = 11,
    retries: int = 3,
) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return generate_offline_fallback(seed_text, mode=mode)

    producer_prompt = f"""
Kamu adalah Creative Director & Editor viral untuk kanal short-form vertikal 9:16 bernama 'HAH!' (TikTok, YouTube Shorts, Instagram Reels).

Tugas: Ubah topik '{seed_text}' (mode: {mode}) menjadi naskah cerita pendek 50-58 detik yang dipecah menjadi tepat {target_scenes} segmen:

1. KONSISTENSI TOPIK (WAJIB):
   - Seluruh 11 segmen WAJIB membahas '{seed_text}' dari awal sampai akhir, jangan pernah melenceng ke topik lain.
   - Mulai dari pengalaman sehari-hari penonton agar langsung terasa relevan.

2. STRUKTUR 11 SEGMEN (10-14 KATA PER SEGMEN):
   - Segmen 1 (Hook Kontras): WAJIB dibuka dengan 'Hah masa?!' lalu langsung lempar fakta mengejutkan tentang '{seed_text}'.
   - Segmen 2-4 (Pengalaman Penonton): Gambarkan situasi nyata yang sering dialami penonton terkait '{seed_text}'.
   - Segmen 5-8 (Plot Twist / Rahasia Asli): Ungkap alasan sebenarnya dengan gaya ngobrol santai ('Jadi ceritanya gini...', 'Usut punya usut...', 'Gokilnya lagi...', 'nggak', 'kayak', 'soalnya', 'cuma').
   - Segmen 9-10 (Fakta Penguat): Tambahkan satu detail tambahan yang bikin penonton makin takjub.
   - Segmen 11 (CTA Debat 2 Kubu): Tutup dengan pertanyaan pilihan 2 kubu yang relevan dengan '{seed_text}'.

3. KESESUAIAN VISUAL 100% ('visual_prompt'):
   - Tulis 'visual_prompt' dalam bahasa Inggris (8-12 kata) yang menggambarkan objek, lokasi, dan suasana PERSIS sesuai kalimat narasi segmen tersebut (misal jika narasi bahas susu dan telur di pojok supermarket, tulis: 'grocery shopper walking past colorful snack shelves toward milk fridge at back').
   - 'top_badge': 2-3 kata HURUF KAPITAL singkat untuk kartu sorotan di atas layar.
   - 'voice_text': atur koma dan titik sebagai jeda napas alami, eja istilah asing/angka secara fonetik Indonesia.
   - 'screen_text': tulis ejaan normal untuk subtitle bawah layar.
"""

    client = genai.Client(api_key=api_key)
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=producer_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=NaturalStoryPlan,
                    temperature=0.80,
                ),
            )
            if not response.text:
                raise ValueError("Respons Gemini API kosong.")
            parsed = NaturalStoryPlan.model_validate_json(response.text)
            if not parsed.segments:
                raise ValueError("Daftar segmen kosong.")

            return [
                {
                    "id": idx,
                    "narration": seg.voice_text.strip(),
                    "screen_text": seg.screen_text.strip(),
                    "top_badge": seg.top_badge.strip().upper(),
                    "visual_prompt": seg.visual_prompt.strip(),
                    "bg_color": "#0F172A",
                    "accent_color": "#FACC15",
                }
                for idx, seg in enumerate(parsed.segments, start=1)
            ]
        except Exception as exc:
            print(f"[PERINGATAN] Gemini API percobaan {attempt} gagal: {exc}")
            if attempt < retries:
                time.sleep(3.0 * attempt)

    return generate_offline_fallback(seed_text, mode=mode)
