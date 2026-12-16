import os
import re
import time
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI_MODEL = "gemini-3.5-flash-lite"


class BrollScene(BaseModel):
    narration: str = Field(
        description="Narasi sulih suara bahasa Indonesia percakapan santai (7-11 kata per segmen) yang mengalir alami seperti cerita teman, tanpa tanda hubung panjang."
    )
    visual_keyword: str = Field(
        description="Kata kunci pencarian rekaman B-roll dokumenter/sinematik dalam bahasa Inggris yang spesifik dan hidup (3-5 kata), misal: 'meerkat standing desert wildlife' atau 'ancient roman ruins sunset'."
    )


class DocumentaryScriptPlan(BaseModel):
    scenes: list[BrollScene]


def generate_offline_fallback(
    seed_text: str,
    mode: Literal["topic", "quote"] = "topic",
) -> list[dict]:
    clean_text = re.sub(r"\s+", " ", seed_text).strip()
    raw_scenes = [
        (f"Tau nggak sih? Di balik {clean_text}, ternyata ada fakta tersembunyi yang bikin kita geleng-geleng kepala.", "mysterious ancient history documentary dark"),
        ("Banyak orang mengira semuanya terjadi secara kebetulan, padahal sejarah mencatat hal yang jauh berbeda.", "old historical map magnifying glass"),
        ("Pertama, pernah nggak kamu perhatiin detail kecil yang sering dilewatkan hampir semua orang ini?", "close up eye observation cinematic"),
        ("Detail ini ternyata berfungsi sebagai mekanisme perlindungan alami yang dirancang sangat presisi.", "nature wildlife close up macro"),
        ("Kedua, ada rahasia di balik cara kerjanya yang justru bertolak belakang dari anggapan umum.", "ancient architecture sunlight shadow"),
        ("Para peneliti menemukan bahwa pola ini sudah bertahan ratusan tahun tanpa banyak berubah.", "scientist researcher library archive"),
        ("Ketiga, bagian paling mengejutkan adalah dampak berantainya yang masih terasa sampai hari ini.", "modern city time lapse dusk"),
        ("Kecil-kecil begini, ternyata perannya jauh lebih besar daripada yang terlihat di permukaan.", "dramatic clouds golden hour"),
        (f"Nah menurut kamu, fakta mana nih dari {clean_text} yang paling bikin kamu kaget? Tulis di komentar ya.", "person thinking sunset horizon"),
    ]
    return [
        {
            "id": idx,
            "narration": item[0],
            "visual_keyword": item[1],
            "bg_color": "#0F172A",
            "accent_color": "#FACC15",
        }
        for idx, item in enumerate(raw_scenes, start=1)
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

    producer_brief = f"""
Kamu adalah Professional Creative Producer untuk kanal short-form vertikal 9:16 (TikTok, YouTube Shorts, Instagram Reels) bertema Wawasan, Sejarah Tersembunyi (Hidden History), dan Hidden Knowledge yang membuat penonton otomatis bergumam 'HAH?! Serius?!'.

Gaya penceritaan dan struktur wajib mengikuti referensi dokumenter viral (@tahukahanda22):
1. Durasi target: 45-58 detik total (pecah menjadi tepat {target_scenes} segmen pendek agar visual B-roll berganti dinamis setiap 3-4 detik!).
2. Pola Naskah Wajib:
   - Segmen 1-2 (Hook Rasa Penasaran): Buka dengan sapaan akrab seperti 'Tau nggak sih?...' atau pertanyaan visual yang langsung memancing rasa penasaran terhadap '{seed_text}'.
   - Segmen 3-5 (Fakta Pertama - Lapisan Luar): Jelaskan ciri unik atau detail yang sering salah dipahami orang.
   - Segmen 6-8 (Fakta Kedua - Plot Twist / Hidden Knowledge): Ungkap rahasia mengejutkan, sejarah tersembunyi, atau mekanisme tidak terduga di baliknya.
   - Segmen 9-10 (Fakta Ketiga - Dampak / Skala Luar Biasa): Tambahkan satu fakta lagi yang memperkuat kesan 'kecil-kecil tapi luar biasa' atau 'ternyata selama ini kita keliru'.
   - Segmen 11 (Rangkuman Singkat): Satu kalimat punchline berkesan.
   - Segmen 12 (CTA Komentar Alami): Tutup dengan pertanyaan santai seperti 'Nah menurut kamu, fakta mana nih yang paling keren? Tulis pendapat kamu di kolom komentar ya.'
3. Gaya Bahasa:
   - Bahasa Indonesia percakapan sehari-hari yang renyah dan mengalir ('nggak', 'kayak', 'ternyata', 'padahal', 'cuman', 'loh').
   - Setiap segmen berisi 7-11 kata saja agar tempo cepat dan tidak membosankan. DILARANG memakai tanda hubung panjang.
4. Pengarah Visual (visual_keyword):
   - Tulis kata kunci pencarian rekaman nyata/sinematik dalam bahasa Inggris (3-5 kata) yang menggambarkan aksi atau objek nyata per segmen (hindari kata abstrak).
"""

    client = genai.Client(api_key=api_key)
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=producer_brief,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=DocumentaryScriptPlan,
                    temperature=0.75,
                ),
            )
            if not response.text:
                raise ValueError("Respons Gemini API kosong.")
            parsed = DocumentaryScriptPlan.model_validate_json(response.text)
            if not parsed.scenes:
                raise ValueError("Daftar segmen kosong.")

            return [
                {
                    "id": idx,
                    "narration": sc.narration.strip(),
                    "visual_keyword": sc.visual_keyword.strip(),
                    "bg_color": "#0F172A",
                    "accent_color": "#FACC15",
                }
                for idx, sc in enumerate(parsed.scenes, start=1)
            ]
        except Exception as exc:
            print(f"[PERINGATAN] Creative Producer percobaan {attempt} gagal: {exc}")
            if attempt < retries:
                time.sleep(2.0 * attempt)

    return generate_offline_fallback(seed_text, mode=mode)
