import os
import re
import time
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI_MODEL = "gemini-3.5-flash-lite"

COLOR_PALETTES = [
    {"bg_color": "#0F172A", "accent_color": "#FACC15"},
    {"bg_color": "#111827", "accent_color": "#38BDF8"},
    {"bg_color": "#090D16", "accent_color": "#34D399"},
    {"bg_color": "#1E1B4B", "accent_color": "#FB7185"},
    {"bg_color": "#18181B", "accent_color": "#F97316"},
]


class SceneItem(BaseModel):
    header: str = Field(description="Label singkat 2-3 kata huruf kapital.")
    narration: str = Field(description="Narasi bahasa Indonesia alami, 7-12 kata, tanpa tanda hubung panjang.")
    visual_keyword: str = Field(description="Kata kunci pencarian latar visual dalam bahasa Inggris (2-4 kata).")


class VideoScriptPlan(BaseModel):
    scenes: list[SceneItem]


def generate_offline_fallback(
    seed_text: str,
    mode: Literal["topic", "quote"] = "topic",
    target_scenes: int = 5,
) -> list[dict]:
    clean_text = re.sub(r"\s+", " ", seed_text).strip()
    if mode == "quote":
        raw_templates = [
            ("KUTIPAN HARI INI", f"Pernahkah kamu merenungi kalimat ini: {clean_text}.", "warm sunset sky clouds"),
            ("MAKNA MENDALAM", "Sering kali kita terburu-buru mengejar hasil sampai lupa menikmati proses bernapas.", "calm evening mountain road"),
            ("PENGINGAT DIRI", "Tidak apa-apa berjalan pelan asalkan langkahmu tetap menuju arah yang benar.", "quiet night city lights"),
            ("TENANG SEJENAK", "Istirahatkan pikiranmu sejenak sebelum kembali melangkah esok hari.", "misty forest morning light"),
            ("LANGKAH SELANJUTNYA", "Simpan pengingat ini untuk hari ketika pikiranmu terasa penuh sesak.", "starry night horizon"),
        ]
    else:
        raw_templates = [
            ("HOOK UTAMA", f"Banyak orang masih salah paham soal {clean_text} dan melewatkan peluang besarnya.", "abstract glowing dark technology"),
            ("FAKTA PENTING", f"Kunci utama menguasai {clean_text} dimulai dari sistem kerja yang konsisten setiap hari.", "futuristic digital network"),
            ("KESALAHAN UMUM", "Terlalu fokus pada hasil instan justru membuat proses belajar terasa sangat melelahkan.", "minimalist dark workspace"),
            ("CARA KERJA", "Memecah proses besar menjadi langkah kecil membuat semuanya jauh lebih mudah dijalankan.", "geometric neon light lines"),
            ("AKSI NYATA", f"Mulai terapkan langkah kecil tentang {clean_text} hari ini dan lihat perubahannya.", "sunrise horizon minimal"),
        ]

    scenes_data = []
    for idx in range(target_scenes):
        header, narration, kw = raw_templates[idx % len(raw_templates)]
        palette = COLOR_PALETTES[idx % len(COLOR_PALETTES)]
        scenes_data.append({
            "id": idx + 1,
            "header": header.upper(),
            "narration": narration,
            "visual_keyword": kw,
            "bg_color": palette["bg_color"],
            "accent_color": palette["accent_color"],
        })
    return scenes_data


def generate_scenes_data(
    seed_text: str,
    mode: Literal["topic", "quote"] = "topic",
    target_scenes: int = 5,
    retries: int = 2,
) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return generate_offline_fallback(seed_text, mode=mode, target_scenes=target_scenes)

    if mode == "quote":
        task_instruction = (
            f"Buat naskah video pendek vertikal 9:16 reflektif dari kutipan/lirik: '{seed_text}'. "
            f"Segmen 1 wajib membacakan inti kutipan dengan kuat, diikuti refleksi hangat."
        )
    else:
        task_instruction = (
            f"Buat naskah video pendek vertikal 9:16 informatif tentang topik: '{seed_text}'. "
            f"Segmen 1 wajib berisi hook 3 detik pertama yang memancing rasa penasaran."
        )

    prompt = (
        f"{task_instruction}\n"
        f"Buat tepat {target_scenes} segmen. Setiap narasi wajib berbahasa Indonesia alami (7-12 kata), "
        f"tanpa kalimat pembuka klise, dan tanpa karakter tanda hubung panjang."
    )

    client = genai.Client(api_key=api_key)
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VideoScriptPlan,
                    temperature=0.7,
                ),
            )
            if not response.text:
                raise ValueError("Respons Gemini API kosong.")
            parsed = VideoScriptPlan.model_validate_json(response.text)
            if not parsed.scenes:
                raise ValueError("Daftar segmen kosong.")

            scenes_data = []
            for idx, item in enumerate(parsed.scenes):
                palette = COLOR_PALETTES[idx % len(COLOR_PALETTES)]
                scenes_data.append({
                    "id": idx + 1,
                    "header": item.header.strip().upper(),
                    "narration": item.narration.strip(),
                    "visual_keyword": item.visual_keyword.strip(),
                    "bg_color": palette["bg_color"],
                    "accent_color": palette["accent_color"],
                })
            return scenes_data
        except Exception as exc:
            print(f"[PERINGATAN] Gemini API percobaan {attempt} gagal: {exc}")
            if attempt < retries:
                time.sleep(2.0 * attempt)

    return generate_offline_fallback(seed_text, mode=mode, target_scenes=target_scenes)
