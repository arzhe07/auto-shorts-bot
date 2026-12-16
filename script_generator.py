import os
import time
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

PRIMARY_MODEL = "gemini-3.5-flash-lite"
BACKUP_MODEL = "gemini-3.5-flash"


class ViralSegment(BaseModel):
    voice_text: str = Field(
        description="Teks sulih suara bahasa Indonesia percakapan santai & ekspresif (9-12 kata). Gunakan koma, titik, dan tanda tanya untuk mengatur intonasi heran. Eja istilah asing dan angka secara fonetik Indonesia."
    )
    screen_text: str = Field(
        description="Teks subtitle bersih di layar (9-12 kata) dengan ejaan normal."
    )
    top_badge: str = Field(
        description="2-3 kata HURUF KAPITAL singkat untuk lencana sorotan di atas layar (contoh: 'HAH!!, MASA SIH!?', 'BUKAN KEBETULAN', 'FAKTA ASLI', 'PLOT TWIST', 'TIM MANA KAMU?')."
    )
    pixabay_query: str = Field(
        description="2 kata kunci bahasa Inggris paling akurat dan umum untuk mencari stok video MP4 di Pixabay yang sesuai adegan ini."
    )
    ai_visual_prompt: str = Field(
        description="Deskripsi visual sinematik 8-12 kata bahasa Inggris yang menggambarkan objek dan aksi persis sesuai kalimat narasi segmen ini."
    )


class ViralStoryPlan(BaseModel):
    angle_type: Literal["everyday_hidden_design", "hidden_psychology", "butterfly_effect_history"]
    video_title: str = Field(
        description="Judul video viral pendek (45-65 karakter) yang memicu rasa penasaran tinggi untuk YouTube Shorts, TikTok, dan Reels."
    )
    video_description: str = Field(
        description="Deskripsi video singkat 2-3 kalimat yang menarik, mengandung kata kunci topik, dan mengajak penonton berkomentar."
    )
    video_hashtags: list[str] = Field(
        description="6-8 hashtag relevan diawali tanda pagar # (contoh: ['#faktaunik', '#tahukahkamu', '#hahmasasih', '#shorts', '#edukasi'])."
    )
    segments: list[ViralSegment]


class ContentIdeaItem(BaseModel):
    category: str = Field(
        description="Kategori singkat (contoh: 'Psikologi Sehari-hari', 'Desain Tersembunyi', 'Sejarah Unik')."
    )
    topic_command: str = Field(
        description="Judul topik spesifik dalam bahasa Indonesia untuk perintah /buat (10-16 kata, jelas dan memicu rasa penasaran)."
    )
    plot_twist_summary: str = Field(
        description="Bocoran singkat 1 kalimat plot twist utama yang bikin penonton bergumam 'Hah!!, masa sih!?'."
    )


class ViralIdeaBatch(BaseModel):
    ideas: list[ContentIdeaItem]


def generate_scenes_data(
    seed_text: str,
    mode: Literal["topic", "quote", "capcut"] = "topic",
    target_scenes: int = 12,
    retries: int = 3,
) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY kosong! Pastikan Secret GEMINI_API_KEY sudah diisi di GitHub Secrets dan dipanggil di render.yml."
        )

    producer_prompt = f"""
Kamu adalah Creative Director & Scriptwriter viral untuk kanal short-form vertikal 9:16 bernama 'HAH!'.
Gaya bicara narator wajib terdengar seperti teman yang sedang bercerita dengan nada heran, penasaran, ekspresif, dan ceplas-ceplos khas anak muda Indonesia.

Buat paket konten lengkap (judul, deskripsi, hashtag, dan naskah 45-55 detik) untuk topik: '{seed_text}' (mode: {mode}), dipecah menjadi tepat {target_scenes} segmen pendek (masing-masing 9-12 kata agar klip video berganti cepat tiap 3-4 detik):

ATURAN GAYA BICARA & SIGNATURE HOOK (WAJIB):
1. Segmen 1 (Hook Pembuka): WAJIB diawali persis satu kali saja dengan kalimat:
   "Hah!!, masa sih!?"
   JANGAN diulang dua kali. Setelah "Hah!!, masa sih!?", langsung sambung dengan fakta mengejutkan atau kontras tajam soal '{seed_text}'.
2. Gunakan bahasa lisan sehari-hari yang renyah dan ekspresif ('kok bisa ya', 'nggak nyangka banget', 'padahal nih ya', 'usut punya usut', 'gokilnya lagi', 'cuma', 'loh').
3. Dilarang memakai bahasa baku kaku atau kata urutan ('Pertama', 'Kedua', 'Ketiga', 'Oleh karena itu', 'Fenomena', 'Signifikan', 'Kesimpulannya').
4. 100% fokus pada topik '{seed_text}' dari awal sampai akhir tanpa melenceng ke topik lain.

ALUR 12 SEGMEN:
- Segmen 1 (Hook): "Hah!!, masa sih!?" + fakta kaget pembuka tentang '{seed_text}'.
- Segmen 2-4 (Relatable Scene): Gambarkan pengalaman nyata yang sering dialami penonton sehari-hari terkait '{seed_text}'.
- Segmen 5-9 (Plot Twist & Rahasia Asli): Ungkap alasan teknis, sejarah, atau psikologis sebenarnya di balik '{seed_text}'.
- Segmen 10-11 (Fakta Penguat): Tambahkan satu detail tambahan yang bikin penonton makin takjub.
- Segmen 12 (CTA Komentar 2 Kubu): Tutup dengan pertanyaan pilihan 2 kubu yang memancing komentar penonton.

ATURAN METADATA & VISUAL:
- 'video_title': judul klik-tinggi tanpa clickbait bohong (45-65 karakter).
- 'video_description': 2-3 kalimat ringkas yang merangkum rasa penasaran + pertanyaan interaksi.
- 'video_hashtags': 6-8 tagar relevan dengan tanda # tanpa spasi.
- 'pixabay_query': 2 kata benda bahasa Inggris paling relevan dengan adegan segmen ini untuk pencarian stok video Pixabay (berbeda di setiap segmen).
- 'ai_visual_prompt': deskripsi adegan 8-12 kata bahasa Inggris yang menggambarkan objek dan situasi persis seperti isi narasi segmen ini.
- 'top_badge': 2-3 kata HURUF KAPITAL singkat untuk kartu sorotan di bagian atas layar (Segmen 1 wajib 'HAH!!, MASA SIH!?').
- 'voice_text': atur tanda koma, titik, dan tanda tanya untuk jeda napas dan intonasi heran yang natural; eja kata asing/angka secara fonetik Indonesia.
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
                    temperature=0.85,
                ),
            )
            if not response.text:
                raise ValueError(f"Respons kosong dari model {model_to_use}.")
            parsed = ViralStoryPlan.model_validate_json(response.text)
            if not parsed.segments:
                raise ValueError("Daftar segmen kosong.")

            clean_tags = [
                tag if tag.startswith("#") else f"#{tag.lstrip('#')}"
                for tag in parsed.video_hashtags
                if tag.strip()
            ]
            print(f"[GEMINI OK] Model: {model_to_use} | Judul: {parsed.video_title}")
            return {
                "title": parsed.video_title.strip(),
                "description": parsed.video_description.strip(),
                "hashtags": " ".join(clean_tags),
                "scenes": [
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
                ],
            }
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
Buatkan tepat {count} ide konten wawasan yang memicu reaksi spontan 'Hah!!, masa sih!?', {focus_clause}

ATURAN WAJIB:
1. Hindari fakta klise yang sudah terlalu sering dibahas (jangan bahas jerapah, gurita 3 jantung, atau kelelawar).
2. Pilih hal yang dekat dengan kehidupan sehari-hari atau sejarah/sains yang punya plot twist mengejutkan.
3. Pada 'topic_command', tulis kalimat topik lengkap siap pakai (misal: 'Kenapa tombol snooze di alarm HP selalu disetel 9 menit dan bukan 10 menit').
4. Pada 'plot_twist_summary', jelaskan inti kejutannya dalam 1 kalimat ringkas dengan gaya bahasa santai.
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
