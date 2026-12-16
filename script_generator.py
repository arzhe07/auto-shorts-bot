import os
import re
import time
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI_MODEL = "gemini-3.5-flash-lite"


class NaturalSegment(BaseModel):
    voice_text: str = Field(
        description="Teks khusus sulih suara TTS (10-14 kata) dengan gaya ngobrol santai anak muda Indonesia. Gunakan koma, titik, dan '...' untuk jeda napas alami. Tulis ejaan fonetik untuk kata asing/angka (misal: 'saleri', 'ji pi es', 'seribu sembilan ratus empat puluh lima')."
    )
    screen_text: str = Field(
        description="Teks subtitle bersih di layar (10-14 kata) dengan ejaan normal tanpa elipsis berlebihan."
    )
    visual_keyword: str = Field(
        description="2 kata benda bahasa Inggris yang sangat konkret dan berbeda tiap segmen (contoh: 'roman soldier', 'salt crystals', 'gold coins', 'ancient ruins')."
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
            f"Hah masa?! Soal {clean_text} ini... ternyata ada cerita aslinya yang bikin melongo.",
            f"Hah masa?! Soal {clean_text} ini ternyata ada cerita aslinya yang bikin melongo.",
            "ancient ruins",
        ),
        (
            "Selama ini kita ngiranya ya biasa aja... padahal kalau ditarik ke belakang, beda jauh.",
            "Selama ini kita ngiranya ya biasa aja, padahal kalau ditarik ke belakang beda jauh.",
            "old book",
        ),
        (
            "Jadi ceritanya gini... dulu banget, benda yang keliatannya sepele ini justru rebutan banyak orang.",
            "Jadi ceritanya gini, dulu banget benda yang keliatannya sepele ini justru rebutan banyak orang.",
            "gold coins",
        ),
        (
            "Harganya bahkan bisa setara sama barang mewah yang cuma dimiliki kalangan atas waktu itu.",
            "Harganya bahkan bisa setara sama barang mewah yang cuma dimiliki kalangan atas waktu itu.",
            "roman statue",
        ),
        (
            "Soalnya zaman dulu belum ada alat modern kayak yang kita pakai tiap hari sekarang.",
            "Soalnya zaman dulu belum ada alat modern kayak yang kita pakai tiap hari sekarang.",
            "fire torch",
        ),
        (
            "Kalau nggak ada benda ini... perjalanan jauh bakal berantakan dan susah bertahan hidup.",
            "Kalau nggak ada benda ini, perjalanan jauh bakal berantakan dan susah bertahan hidup.",
            "sailing ship",
        ),
        (
            "Gokilnya lagi, jejak kebiasaan kuno ini masih kebawa sampai ke obrolan kita hari ini.",
            "Gokilnya lagi, jejak kebiasaan kuno ini masih kebawa sampai ke obrolan kita hari ini.",
            "world map",
        ),
        (
            f"Kalau kamu baru denger fakta soal {clean_text} ini... coba deh komen di bawah.",
            f"Kalau kamu baru denger fakta soal {clean_text} ini, coba deh komen di bawah.",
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
Kamu adalah kreator konten cerita pendek Indonesia bergaya ngobrol santai seperti di tongkrongan (mirip gaya penceritaan @tahukahanda22), bukan pembaca berita dan bukan robot AI.

Buatkan cerita pendek berdurasi 50-60 detik dari topik '{seed_text}' (mode: {mode}) yang dipecah menjadi tepat {target_scenes} segmen:

ATURAN WAJIB ANTI-BAHASA AI:
1. DILARANG KERAS memakai kata urutan kaku seperti 'Pertama', 'Kedua', 'Ketiga', 'Selain itu', 'Oleh karena itu', 'Kesimpulannya'.
2. DILARANG memakai kata baku/akademis khas AI seperti 'mekanisme', 'fenomena', 'signifikan', 'dampak berantai', 'peradaban', 'ekspedisi', 'mengungkapkan fakta', 'tidak terduga'.
3. Ganti dengan bahasa lisan sehari-hari yang hidup: 'Jadi ceritanya gini...', 'Nah yang bikin geleng-geleng...', 'Usut punya usut...', 'Gokilnya lagi...', 'Pantesan aja...', 'nggak', 'kayak', 'soalnya', 'cuma', 'loh', 'sih'.
4. Segmen 1 wajib dibuka dengan ekspresi heran 'Hah masa?!...' diikuti hal yang bikin penonton langsung penasaran.
5. Segmen terakhir ditutup dengan ajakan ngobrol santai ke kolom komentar, bukan kalimat kaku.

ATURAN PENGUCAPAN SUARA (voice_text) vs LAYAR (screen_text):
- Pada 'voice_text' (10-14 kata): sisipkan tanda '...' atau koma pendek sebagai jeda napas dan intonasi heran agar mesin TTS terdengar seperti manusia bercerita. Ubah semua kata bahasa Inggris/asing dan angka menjadi ejaan bunyi bahasa Indonesia ('salary' -> 'saleri', 'GPS' -> 'ji pi es', '1945' -> 'seribu sembilan ratus empat puluh lima').
- Pada 'screen_text' (10-14 kata): tulis ejaan normal yang bersih untuk subtitle layar.
- Pada 'visual_keyword': tulis TEPAT 2 KATA BENDA BAHASA INGGRIS konkret dan berbeda di tiap segmen ('roman soldier', 'salt crystals', 'ancient coin', dll).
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
                    temperature=0.85,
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
