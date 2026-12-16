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
    visual_keyword: str = Field(
        description="1 atau 2 kata benda bahasa Inggris yang sangat umum dan nyata (contoh: 'owl', 'forest', 'feather', 'night sky', 'soldier', 'coins')."
    )


class NaturalStoryPlan(BaseModel):
    segments: list[NaturalSegment]


def generate_offline_fallback(
    seed_text: str,
    mode: Literal["topic", "quote"] = "topic",
) -> list[dict]:
    clean_text = re.sub(r"\s+", " ", seed_text).strip()
    raw_segments = [
        (
            f"Hah masa?! Soal {clean_text} ini, ternyata ada fakta tersembunyi yang jarang banget dibahas.",
            f"Hah masa?! Soal {clean_text} ini, ternyata ada fakta tersembunyi yang jarang banget dibahas.",
            "night sky",
        ),
        (
            "Selama ini kita ngiranya ya hal biasa aja, padahal kalau ditelusuri lebih dalam beda jauh.",
            "Selama ini kita ngiranya ya hal biasa aja, padahal kalau ditelusuri lebih dalam beda jauh.",
            "magnifying glass",
        ),
        (
            "Jadi ceritanya gini, ada detail kecil yang sering luput dari perhatian kita sehari-hari.",
            "Jadi ceritanya gini, ada detail kecil yang sering luput dari perhatian kita sehari-hari.",
            "nature forest",
        ),
        (
            "Detail inilah yang sebenarnya jadi kunci utama kenapa hal itu bisa terjadi secara alami.",
            "Detail inilah yang sebenarnya jadi kunci utama kenapa hal itu bisa terjadi secara alami.",
            "science laboratory",
        ),
        (
            "Banyak peneliti sempat heran sebelum akhirnya menemukan pola tersembunyi di baliknya.",
            "Banyak peneliti sempat heran sebelum akhirnya menemukan pola tersembunyi di baliknya.",
            "old library",
        ),
        (
            "Gokilnya lagi, prinsip yang sama ternyata juga menginspirasi banyak teknologi modern sekarang.",
            "Gokilnya lagi, prinsip yang sama ternyata juga menginspirasi banyak teknologi modern sekarang.",
            "modern technology",
        ),
        (
            "Kalau kamu baru dengar fakta unik ini, coba tulis pendapat kamu di kolom komentar ya.",
            "Kalau kamu baru dengar fakta unik ini, coba tulis pendapat kamu di kolom komentar ya.",
            "earth planet",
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
    retries: int = 3,
) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] GEMINI_API_KEY kosong di GitHub Secrets!")
        return generate_offline_fallback(seed_text, mode=mode)

    producer_prompt = f"""
Kamu adalah kreator konten cerita pendek Indonesia bergaya ngobrol santai (mirip gaya penceritaan @tahukahanda22), bukan pembaca berita dan bukan robot AI.

Buatkan cerita pendek berdurasi 50-58 detik khusus membahas topik: '{seed_text}' (mode: {mode}), dipecah menjadi tepat {target_scenes} segmen:

ATURAN WAJIB:
1. Fokus 100% membahas fakta nyata, sains, atau sejarah spesifik tentang '{seed_text}'.
2. DILARANG memakai kata urutan kaku ('Pertama', 'Kedua', 'Ketiga', 'Selain itu', 'Kesimpulannya') atau kata baku ('mekanisme', 'fenomena', 'signifikan').
3. Gunakan bahasa lisan sehari-hari yang hidup: 'Jadi ceritanya gini...', 'Nah yang bikin geleng-geleng...', 'Usut punya usut...', 'Gokilnya lagi...', 'nggak', 'kayak', 'soalnya', 'cuma', 'loh'.
4. Segmen 1 wajib dibuka dengan ekspresi heran 'Hah masa?!...' diikuti inti misteri dari '{seed_text}'.
5. Segmen terakhir ditutup dengan ajakan ngobrol santai ke kolom komentar.
6. Pada 'voice_text' (10-14 kata): atur koma dan titik sebagai jeda napas alami, dan eja kata asing secara fonetik Indonesia.
7. Pada 'screen_text' (10-14 kata): tulis ejaan normal untuk subtitle layar.
8. Pada 'visual_keyword': tulis 1 atau 2 kata benda bahasa Inggris yang sangat umum dan berbeda tiap segmen (misal: 'owl flying', 'feather closeup', 'dark forest', 'airplane wing', 'microphone').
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
                    temperature=0.82,
                ),
            )
            if not response.text:
                raise ValueError("Respons Gemini API kosong.")
            parsed = NaturalStoryPlan.model_validate_json(response.text)
            if not parsed.segments:
                raise ValueError("Daftar segmen kosong.")

            print(f"[GEMINI OK] Berhasil menyusun {len(parsed.segments)} segmen naskah.")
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
            print(f"[PERINGATAN] Gemini API percobaan {attempt} gagal: {exc}")
            if attempt < retries:
                time.sleep(3.0 * attempt)

    return generate_offline_fallback(seed_text, mode=mode)
