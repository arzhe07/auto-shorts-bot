import os
import re
import time
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI_MODEL = "gemini-3.5-flash-lite"


class OptimizedSegment(BaseModel):
    voice_text: str = Field(
        description="Teks narasi suara bahasa Indonesia percakapan santai (11-15 kata per segmen). Gunakan ejaan fonetik untuk istilah asing/angka (misal: 'saleri', 'ji pi es', 'seribu sembilan ratus empat puluh lima')."
    )
    screen_text: str = Field(
        description="Teks subtitle bersih di layar (11-15 kata) dengan ejaan asli yang mudah dibaca."
    )
    visual_keyword: str = Field(
        description="2 kata benda bahasa Inggris yang sangat konkret dan visual untuk mencari rekaman B-roll nyata (contoh: 'roman soldier', 'salt crystals', 'gold coins', 'ancient ruins', 'ocean waves'). DILARANG memakai kata abstrak."
    )


class ProductionScriptPlan(BaseModel):
    angle_used: Literal["mitos_vs_fakta", "hidden_history", "cara_kerja_tersembunyi"]
    segments: list[OptimizedSegment]


def generate_offline_fallback(
    seed_text: str,
    mode: Literal["topic", "quote"] = "topic",
) -> list[dict]:
    clean_text = re.sub(r"\s+", " ", seed_text).strip()
    raw_segments = [
        (
            f"Hah masa?! Ternyata di balik {clean_text}, ada fakta sejarah gila yang jarang orang tahu.",
            f"Hah masa?! Ternyata di balik {clean_text}, ada fakta sejarah gila yang jarang orang tahu.",
            "ancient ruins",
        ),
        (
            "Banyak dari kita mengira hal ini cuma mitos biasa, padahal bukti aslinya tercatat jelas.",
            "Banyak dari kita mengira hal ini cuma mitos biasa, padahal bukti aslinya tercatat jelas.",
            "old book",
        ),
        (
            "Kalau kita mundur ke masa lalu, benda yang sekarang kelihatan sepele ini punya nilai tinggi.",
            "Kalau kita mundur ke masa lalu, benda yang sekarang kelihatan sepele ini punya nilai tinggi.",
            "gold coins",
        ),
        (
            "Bahkan di beberapa peradaban kuno, nilainya bisa menyaingi logam mulia yang paling diburu.",
            "Bahkan di beberapa peradaban kuno, nilainya bisa menyaingi logam mulia yang paling diburu.",
            "roman statue",
        ),
        (
            "Alasannya sederhana tapi krusial, karena saat itu belum ada teknologi modern seperti sekarang.",
            "Alasannya sederhana tapi krusial, karena saat itu belum ada teknologi modern seperti sekarang.",
            "fire torch",
        ),
        (
            "Tanpa benda ini, perjalanan jauh dan ekspedisi besar mustahil bisa bertahan lama.",
            "Tanpa benda ini, perjalanan jauh dan ekspedisi besar mustahil bisa bertahan lama.",
            "sailing ship",
        ),
        (
            "Uniknya lagi, jejak kebiasaan lama ini masih nempel di bahasa yang kita pakai tiap hari.",
            "Uniknya lagi, jejak kebiasaan lama ini masih nempel di bahasa yang kita pakai tiap hari.",
            "world map",
        ),
        (
            f"Nah menurut kamu, fakta mana dari {clean_text} yang paling bikin kaget? Tulis di komentar ya.",
            f"Nah menurut kamu, fakta mana dari {clean_text} yang paling bikin kaget? Tulis di komentar ya.",
            "earth space",
        ),
    ]
    return [
        {
            "id": idx,
            "narration": item[0],
            "screen_text": item[1],
            "visual_keyword": item[2],
            "bg_color": "#0F172A",
            "accent_color": "#FACC15",
        }
        for idx, item in enumerate(raw_segments, start=1)
    ]


def generate_scenes_data(
    seed_text: str,
    mode: Literal["topic", "quote"] = "topic",
    target_scenes: int = 12,
    retries: int = 2,
) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return generate_offline_fallback(seed_text, mode=mode)

    producer_prompt = f"""
Kamu adalah Creative Producer profesional untuk kanal short-form vertikal 9:16 (TikTok, YouTube Shorts, Instagram Reels) bergaya dokumenter viral seperti @tahukahanda22 dengan niche Wawasan, Sejarah Tersembunyi, dan Hidden Knowledge.

Susun naskah dari topik '{seed_text}' (mode: {mode}) menjadi tepat {target_scenes} segmen berdurasi total 50-60 detik:
1. STRUKTUR NARASI (11-15 kata per segmen, bahasa Indonesia percakapan santai 'nggak', 'ternyata', 'padahal', 'cuma', 'loh'):
   - Segmen 1-2 (Hook Kaget): WAJIB diawali 'Hah masa?!' lalu langsung lempar kontras mengejutkan tentang '{seed_text}'.
   - Segmen 3-5 (Konteks & Kontras): Bandingkan kondisi sekarang dengan fakta zaman dulu atau lapisan tersembunyinya.
   - Segmen 6-9 (Fakta Inti / Hidden Knowledge): Ceritakan mekanisme atau kisah sejarah spesifik yang bikin penonton bergumam 'Hah, serius?!'.
   - Segmen 10-11 (Dampak Modern): Hubungkan fakta tersebut dengan kehidupan kita sekarang.
   - Segmen 12 (CTA Komentar): Pertanyaan ringan yang memancing penonton komentar.
2. ATURAN VISUAL KEYWORD (SANGAT PENTING):
   - Isi 'visual_keyword' dengan TEPAT 2 KATA BENDA BAHASA INGGRIS yang nyata dan berbeda di setiap segmen (contoh: 'roman soldier', 'salt harvest', 'gold coins', 'dried meat', 'ancient road', 'office worker').
   - DILARANG mengulang kata kunci yang sama antar segmen dan DILARANG memakai kata abstrak.
3. ATURAN SUARA (AI VOICE):
   - Pada 'voice_text', tulis ejaan fonetik Indonesia untuk istilah asing/tahun agar dilafalkan mulus oleh TTS ('salarium' -> 'salarium', 'salary' -> 'saleri').
   - Pada 'screen_text', tulis ejaan normal untuk tampilan subtitle layar.
"""

    client = genai.Client(api_key=api_key)
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=producer_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ProductionScriptPlan,
                    temperature=0.75,
                ),
            )
            if not response.text:
                raise ValueError("Respons Gemini API kosong.")
            parsed = ProductionScriptPlan.model_validate_json(response.text)
            if not parsed.segments:
                raise ValueError("Daftar segmen kosong.")

            return [
                {
                    "id": idx,
                    "narration": seg.voice_text.strip(),
                    "screen_text": seg.screen_text.strip(),
                    "visual_keyword": seg.visual_keyword.strip(),
                    "bg_color": "#0F172A",
                    "accent_color": "#FACC15",
                }
                for idx, seg in enumerate(parsed.segments, start=1)
            ]
        except Exception as exc:
            print(f"[PERINGATAN] Produksi naskah percobaan {attempt} gagal: {exc}")
            if attempt < retries:
                time.sleep(2.0 * attempt)

    return generate_offline_fallback(seed_text, mode=mode)
