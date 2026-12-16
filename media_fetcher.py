import re
import subprocess
import time
from pathlib import Path
from urllib.parse import quote
import requests

HEADERS = {
    "User-Agent": "AutoShortsBot/1.0 (https://github.com/arzhe07/auto-shorts-bot; contact@arzhe07.dev)"
}
MIN_VALID_BYTES = 15 * 1024
USED_URLS: set[str] = set()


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
        return len(lines) >= 3 and lines[0] == "video" and int(lines[1]) >= 320 and int(lines[2]) >= 320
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
                USED_URLS.add(url)
                return True
            if dest_path.exists():
                dest_path.unlink()
        except Exception:
            if dest_path.exists():
                dest_path.unlink()
            if attempt < retries:
                time.sleep(2.5 * attempt)
    return False


def fetch_ai_scene_illustration(visual_prompt: str, output_dir: Path, scene_id: int) -> Path | None:
    clean_prompt = re.sub(r"[^\w\s,-]", "", visual_prompt).strip() or "modern lifestyle photography"
    full_prompt = (
        f"{clean_prompt}, editorial documentary photography, vibrant natural lighting, "
        f"sharp focus, 4k realistic, vertical composition, no text, no watermark"
    )
    time.sleep(2.5)
    for model_name in ("flux", "turbo"):
        url = (
            f"https://image.pollinations.ai/prompt/{quote(full_prompt)}"
            f"?width=1080&height=1920&nologo=true&model={model_name}&seed={scene_id * 521}"
        )
        target = output_dir / f"scene_{scene_id}.jpg"
        if download_with_retry(url, target, timeout=45, retries=1):
            return target
    return None


def fetch_wikimedia_relevant_photo(visual_prompt: str, output_dir: Path, scene_id: int) -> Path | None:
    # Hanya ambil kata kunci spesifik dari prompt, TANPA fallback acak hutan/sejarah
    stop_words = {"with", "and", "the", "from", "into", "past", "toward", "inside", "for", "at", "in", "on", "of"}
    words = [
        w for w in re.sub(r"[^\w\s]", " ", visual_prompt.lower()).split()
        if len(w) > 3 and w not in stop_words
    ]
    if len(words) < 2:
        return None

    query = " ".join(words[:2])
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": 6,
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": 1280,
    }
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            headers=HEADERS,
            params=params,
            timeout=15,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            info_list = page.get("imageinfo", [])
            if not info_list:
                continue
            info = info_list[0]
            mime = info.get("mime", "")
            if mime not in ("image/jpeg", "image/png", "image/webp"):
                continue
            img_url = info.get("thumburl") or info.get("url")
            if not img_url or img_url in USED_URLS:
                continue
            ext = ".png" if mime == "image/png" else ".jpg"
            target = output_dir / f"scene_{scene_id}{ext}"
            if download_with_retry(img_url, target, timeout=20, retries=1):
                return target
    except Exception:
        return None
    return None


def fetch_visual_for_scene(scene: dict, output_dir: Path, prefer_ai_art: bool = False) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_id = scene["id"]
    prompt = scene.get("visual_prompt") or scene.get("visual_keyword") or scene.get("screen_text") or "modern scene"

    # Prioritas 1: Gambar sinematik yang dilukis persis sesuai isi adegan
    # Prioritas 2: Foto Wikimedia yang benar-benar cocok dengan 2 kata kunci spesifik adegan
    for provider in (fetch_ai_scene_illustration, fetch_wikimedia_relevant_photo):
        media_path = provider(prompt, output_dir, scene_id)
        if media_path:
            print(f"[VISUAL MATCH] Segmen {scene_id} -> {media_path.name} ({prompt[:40]}...)")
            return media_path

    print(f"[VISUAL SKIP] Segmen {scene_id} tidak menemukan visual yang cocok.")
    return None
