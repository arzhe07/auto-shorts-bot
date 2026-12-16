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
        description="Teks khusus sulih suara TTS (7-11 kata). Gunakan ejaan fonetik bahasa Indonesia untuk singkatan/istilah asing (misal: 'ji pi es', 'wai fai', 'saleri', 'seribu sembilan ratus empat puluh lima'), bertanda baca koma/titik presisi, tanpa simbol aneh atau tanda hubung panjang."
    )
    screen_text: str = Field(
        description="Teks subtitle bersih untuk layar (7-11 kata) dengan penulisan alami (misal: 'GPS', 'WiFi', 'salary', '1945')."
    )
    visual_keyword: str = Field(
        description="Kata kunci pencarian foto/rekaman B-roll nyata dalam bahasa Inggris (3-5 kata spesifik), misal: 'roman silver coins ancient history'."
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
            f"Hah masa?! Di balik {clean_text}, ternyata ada fakta tersembunyi yang bikin kaget.",
            f"Hah masa?! Di balik {clean_text}, ternyata ada fakta tersembunyi yang bikin kaget.",
            "mysterious ancient history documentary dark",
        ),
        (
            "Banyak orang mengira semuanya terjadi kebetulan, padahal catatan sejarah berkata lain.",
            "Banyak orang mengira semuanya terjadi kebetulan, padahal catatan sejarah berkata lain.",
            "old historical map magnifying glass",
        ),
        (
            "Pertama, coba perhatikan detail kecil yang sering dilewatkan hampir semua orang ini.",
            "Pertama, coba perhatikan detail kecil yang sering dilewatkan hampir semua orang ini.",
            "close up eye observation cinematic",
        ),
        (
            "Detail ini sebenarnya berfungsi sebagai mekanisme perlindungan yang dirancang sangat presisi.",
            "Detail ini sebenarnya berfungsi sebagai mekanisme perlindungan yang dirancang sangat presisi.",
            "nature wildlife close up macro",
        ),
        (
            "Kedua, rahasia cara kerjanya justru bertolak belakang dari anggapan umum selama ini.",
            "Kedua, rahasia cara kerjanya justru bertolak belakang dari anggapan umum selama ini.",
            "ancient architecture sunlight shadow",
        ),
        (
            "Para peneliti menemukan pola ini sudah bertahan ratusan tahun tanpa banyak berubah.",
            "Para peneliti menemukan pola ini sudah bertahan ratusan tahun tanpa banyak berubah.",
            "scientist researcher library archive",
        ),
        (
            "Ketiga, dampak berantainya ternyata masih terasa langsung dalam kehidupan kita hari ini.",
            "Ketiga, dampak berantainya ternyata masih terasa langsung dalam kehidupan kita hari ini.",
            "modern city time lapse dusk",
        ),
        (
            f"Nah menurut kamu, bagian mana dari {clean_text} yang paling bikin melongo? Tulis di komentar ya.",
            f"Nah menurut kamu, bagian mana dari {clean_text} yang paling bikin melongo? Tulis di komentar ya.",
            "person thinking sunset horizon",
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
    target_scenes: int = 11,
    retries: int = 2,
) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return generate_offline_fallback(seed_text, mode=mode)

    producer_prompt = f"""
Kamu adalah tim produksi konten vertikal 9:16 (YouTube Shorts, TikTok, Instagram Reels) yang menggabungkan tiga keahlian:
1. YOUTUBE RESEARCH: Pilih sudut pandang paling memancing rasa penasaran dari topik '{seed_text}' (mode: {mode}) antara 'mitos_vs_fakta', 'hidden_history', atau 'cara_kerja_tersembunyi' untuk memicu momen 'HAH?! Serius?!'.
2. SCRIPT CREATOR HAH: Pecah naskah menjadi tepat {target_scenes} segmen pendek (durasi total 45-55 detik, masing-masing 7-11 kata agar B-roll berganti tiap 3-4 detik).
   - Segmen 1-2: Hook pembuka wajib diawali ekspresi kaget 'Hah masa?!...' diikuti fakta kontras atau pertanyaan tajam tanpa basa-basi (DILARANG memakai 'Tau nggak sih').
   - Segmen 3-5: Anggapan umum atau lapisan permukaan.
   - Segmen 6-8: Plot twist / rahasia tersembunyi yang mengejutkan.
   - Segmen 9-10: Fakta pendukung / dampak nyata hari ini.
   - Segmen 11: Pertanyaan ringan pemancing komentar.
   Gunakan bahasa Indonesia percakapan lisan yang renyah ('nggak', 'ternyata', 'padahal', 'cuma', 'kayak'). DILARANG memakai tanda hubung panjang.
3. AI VOICE OPTIMIZER:
   - Pada 'voice_text', ubah semua singkatan, angka tahun, dan istilah asing menjadi ejaan fonetik bahasa Indonesia agar tidak salah baca oleh mesin TTS (contoh: 'GPS' -> 'ji pi es', 'WiFi' -> 'wai fai', 'salary' -> 'saleri', '1990' -> 'seribu sembilan ratus sembilan puluh'). Atur koma dan titik sebagai jeda napas alami.
   - Pada 'screen_text', pertahankan ejaan asli yang enak dibaca di layar.
   - Pada 'visual_keyword', tulis 3-5 kata kunci bahasa Inggris konkret untuk mencari foto/B-roll dokumenter nyata.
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
                    temperature=0.72,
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
