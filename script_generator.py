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
        description="1 atau 2 kata benda bahasa Inggris yang sangat umum dan nyata (contoh: 'airplane window', 'supermarket aisle', 'padlock', 'cat paw', 'surgeon')."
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
            f"Hah masa?! Soal {clean_text} ini, ternyata ada alasan tersembunyi yang jarang banget disadari orang.",
            f"Hah masa?! Soal {clean_text} ini, ternyata ada alasan tersembunyi yang jarang banget disadari orang.",
            "magnifying glass",
        ),
        (
            "Selama ini kita ngiranya ya kebetulan aja, padahal desain di baliknya sudah diperhitungkan matang.",
            "Selama ini kita ngiranya ya kebetulan aja, padahal desain di baliknya sudah diperhitungkan matang.",
            "blueprint design",
        ),
        (
            "Jadi ceritanya gini, ada detail kecil yang setiap hari kita lihat tapi sering luput diperhatikan.",
            "Jadi ceritanya gini, ada detail kecil yang setiap hari kita lihat tapi sering luput diperhatikan.",
            "eye closeup",
        ),
        (
            "Kalau detail ini dihilangkan, efeknya bisa langsung bikin fungsi utamanya berantakan.",
            "Kalau detail ini dihilangkan, efeknya bisa langsung bikin fungsi utamanya berantakan.",
            "clock gears",
        ),
        (
            "Gokilnya lagi, trik ini sengaja dirancang mengikuti kebiasaan alami otak dan perilaku manusia.",
            "Gokilnya lagi, trik ini sengaja dirancang mengikuti kebiasaan alami otak dan perilaku manusia.",
            "human brain",
        ),
        (
            "Kalau kamu sendiri, tim yang langsung sadar hal kayak gini atau tim yang baru tahu sekarang?",
            "Kalau kamu sendiri, tim yang langsung sadar hal kayak gini atau tim yang baru tahu sekarang?",
            "question mark",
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
        return generate_offline_fallback(seed_text, mode=mode)

    producer_prompt = f"""
Kamu adalah Creative Producer viral untuk kanal short-form vertikal 9:16 bernama 'HAH!' (TikTok, YouTube Shorts, Instagram Reels).

Tugas: Ubah topik '{seed_text}' (mode: {mode}) menjadi naskah cerita pendek 50-58 detik yang dipecah menjadi tepat {target_scenes} segmen:

1. SUDUT PANDANG KEJUTAN (ANGLE):
   - Pilih sudut paling menggigit antara 'everyday_hidden_design' (fungsi rahasia benda sehari-hari), 'hidden_psychology' (trik psikologi tersembunyi), atau 'butterfly_effect_history' (sejarah unik yang berdampak ke hari ini).
   - Mulai dari pengalaman sehari-hari penonton agar langsung terasa relevan, BUKAN dari definisi buku teks.

2. STRUKTUR 11 SEGMEN (10-14 KATA PER SEGMEN):
   - Segmen 1 (Hook Kontras): WAJIB dibuka dengan 'Hah masa?!' lalu langsung lempar perbandingan ekstrem atau fakta yang memancing rasa kaget.
   - Segmen 2-4 (Pengalaman Penonton): Gambarkan situasi yang sering dialami penonton terkait topik ini.
   - Segmen 5-8 (Plot Twist / Rahasia Asli): Ungkap alasan sebenarnya dengan gaya ngobrol santai ('Jadi ceritanya gini...', 'Usut punya usut...', 'Gokilnya lagi...', 'nggak', 'kayak', 'soalnya', 'cuma').
   - Segmen 9-10 (Fakta Penguat): Tambahkan satu detail tambahan yang bikin penonton makin takjub.
   - Segmen 11 (CTA Debat 2 Kubu): WAJIB tutup dengan pertanyaan pilihan 2 kubu yang memancing komentar (contoh: 'Kamu termasuk tim A atau tim B?').

3. ATURAN ANTI-AI & TEKNIS:
   - DILARANG memakai kata urutan kaku ('Pertama', 'Kedua', 'Ketiga', 'Selain itu', 'Kesimpulannya') atau kata baku ('mekanisme', 'fenomena', 'signifikan').
   - Pada 'voice_text': atur koma dan titik sebagai jeda napas alami, eja istilah asing/angka secara fonetik Indonesia.
   - Pada 'screen_text': tulis ejaan normal yang bersih untuk subtitle layar.
   - Pada 'visual_keyword': tulis 1-2 kata benda bahasa Inggris konkret dan berbeda di setiap segmen untuk pencarian video/foto dokumenter.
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

            print(f"[GEMINI OK] Angle: {parsed.angle_type} | Segmen: {len(parsed.segments)}")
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
