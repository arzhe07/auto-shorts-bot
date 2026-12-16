import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import quote
import requests

HEADERS = {
    "User-Agent": "AutoShortsStudio/3.0 (https://github.com/arzhe07/auto-shorts-bot)"
}
MIN_VALID_BYTES = 20 * 1024
USED_MEDIA_IDS: set[str] = set()


def is_valid_media_file(filepath: Path) -> bool:
    if not filepath.exists() or filepath.stat().st_size < MIN_VALID_BYTES:
        return False
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_type,width,height",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(filepath),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = [line.strip() for line in res.stdout.strip().splitlines() if line.strip()]
        return len(lines) >= 3 and lines[0] == "video" and int(lines[1]) >= 360 and int(lines[2]) >= 360
    except Exception:
        return False


def download_with_retry(url: str, dest_path: Path, timeout: int = 35, retries: int = 2) -> bool:
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                ctype = resp.headers.get("Content-Type", "").lower()
                if "text/html" in ctype or "application/json" in ctype:
                    return False
                with open(dest_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=32768):
                        if chunk:
                            f.write(chunk)
            if is_valid_media_file(dest_path):
                return True
            if dest_path.exists():
                dest_path.unlink()
        except Exception:
            if dest_path.exists():
                dest_path.unlink()
            if attempt < retries:
                time.sleep(2.0 * attempt)
    return False


def build_search_candidates(pixabay_query: str, visual_prompt: str) -> list[str]:
    candidates: list[str] = []
    clean_q = re.sub(r"[^\w\s]", " ", pixabay_query.lower()).strip()
    if clean_q:
        candidates.append(clean_q)
        words_q = clean_q.split()
        if len(words_q) > 1:
            candidates.append(words_q[0])

    stop_words = {"with", "and", "the", "from", "into", "past", "toward", "inside", "for", "at", "in", "on", "of", "close", "shot"}
    prompt_words = [
        w for w in re.sub(r"[^\w\s]", " ", visual_prompt.lower()).split()
        if len(w) > 3 and w not in stop_words
    ]
    if len(prompt_words) >= 2:
        candidates.append(" ".join(prompt_words[:2]))
    if prompt_words:
        candidates.append(prompt_words[0])

    seen = set()
    return [c for c in candidates if not (c in seen or seen.add(c))]


def fetch_pixabay_video(
    pixabay_query: str,
    visual_prompt: str,
    output_dir: Path,
    scene_id: int,
) -> Path | None:
    api_key = os.environ.get("PIXABAY_API_KEY", "").strip()
    if not api_key:
        print("[INFO] PIXABAY_API_KEY belum diisi, melewati pencarian video Pixabay.")
        return None

    for query in build_search_candidates(pixabay_query, visual_prompt)[:3]:
        params = {
            "key": api_key,
            "q": query,
            "video_type": "film",
            "per_page": 10,
            "safesearch": "true",
        }
        try:
            resp = requests.get("https://pixabay.com/api/videos/", params=params, timeout=15)
            resp.raise_for_status()
            hits = resp.json().get("hits", [])
            for hit in hits:
                vid_id = f"pixabay_vid_{hit.get('id')}"
                if vid_id in USED_MEDIA_IDS:
                    continue
                videos = hit.get("videos", {})
                # Pilih ukuran medium (1280x720) atau small (960x540) agar unduhan cepat & tajam
                chosen = videos.get("medium") or videos.get("small") or videos.get("large")
                if not chosen or not chosen.get("url"):
                    continue
                if chosen.get("size", 0) > 15 * 1024 * 1024:
                    continue

                target = output_dir / f"scene_{scene_id}.mp4"
                if download_with_retry(chosen["url"], target, timeout=30, retries=1):
                    USED_MEDIA_IDS.add(vid_id)
                    return target
        except Exception as exc:
            print(f"[PERINGATAN] Pixabay video query '{query}' error: {exc}")
            continue
    return None


def fetch_ai_cinematic_scene(visual_prompt: str, output_dir: Path, scene_id: int) -> Path | None:
    clean_prompt = re.sub(r"[^\w\s,-]", "", visual_prompt).strip() or "cinematic documentary scene"
    styled_prompt = (
        f"{clean_prompt}, high-end commercial documentary film still, "
        f"dramatic studio lighting, shallow depth of field, ultra sharp 4k, vertical 9:16, no text"
    )
    time.sleep(2.2)
    for model_name in ("flux", "turbo"):
        url = (
            f"https://image.pollinations.ai/prompt/{quote(styled_prompt)}"
            f"?width=1080&height=1920&nologo=true&model={model_name}&seed={scene_id * 839 + int(time.time()) % 100}"
        )
        target = output_dir / f"scene_{scene_id}.jpg"
        if download_with_retry(url, target, timeout=45, retries=2):
            return target
    return None


def fetch_visual_for_scene(scene: dict, output_dir: Path, prefer_ai_art: bool = False) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_id = scene["id"]
    pixabay_query = scene.get("pixabay_query") or ""
    visual_prompt = scene.get("visual_prompt") or scene.get("screen_text") or "cinematic scene"

    # Prioritas 1: Video B-roll MP4 bergerak dari Pixabay yang cocok dengan topik
    vid_path = fetch_pixabay_video(pixabay_query, visual_prompt, output_dir, scene_id)
    if vid_path:
        print(f"[VIDEO OK] Segmen {scene_id} ({pixabay_query}) -> {vid_path.name}")
        return vid_path

    # Prioritas 2: Ilustrasi sinematik kustom 9:16 yang menggambarkan adegan secara literal
    ai_path = fetch_ai_cinematic_scene(visual_prompt, output_dir, scene_id)
    if ai_path:
        print(f"[AI SCENE OK] Segmen {scene_id} -> {ai_path.name} ({visual_prompt[:45]}...)")
        return ai_path

    print(f"[VISUAL GAGAL] Segmen {scene_id} gagal mendapatkan media.")
    return None
