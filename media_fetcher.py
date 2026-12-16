import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import quote
import requests

HEADERS = {"User-Agent": "AutoShortsPipeline/1.0"}
MIN_VALID_BYTES = 5 * 1024


def is_valid_visual_file(filepath: Path) -> bool:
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


def download_binary_with_retry(url: str, dest_path: Path, timeout: int = 25, retries: int = 2) -> bool:
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                if "text/html" in resp.headers.get("Content-Type", "").lower():
                    return False
                with open(dest_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=16384):
                        if chunk:
                            f.write(chunk)
            if is_valid_visual_file(dest_path):
                return True
            if dest_path.exists():
                dest_path.unlink()
        except Exception:
            if dest_path.exists():
                dest_path.unlink()
            if attempt < retries:
                time.sleep(1.5 * attempt)
    return False


def fetch_wikimedia_image(keyword: str, output_dir: Path, scene_id: int) -> Path | None:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {keyword}",
        "gsrnamespace": 6,
        "gsrlimit": 5,
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": 1080,
    }
    try:
        resp = requests.get("https://commons.wikimedia.org/w/api.php", headers=HEADERS, params=params, timeout=15)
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
            if not img_url:
                continue
            ext = ".png" if mime == "image/png" else ".jpg"
            target = output_dir / f"scene_{scene_id}{ext}"
            if download_binary_with_retry(img_url, target, timeout=20):
                return target
    except Exception:
        return None
    return None


def fetch_pollinations_vertical_image(keyword: str, output_dir: Path, scene_id: int) -> Path | None:
    clean_kw = re.sub(r"[^\w\s,-]", "", keyword).strip()
    if not clean_kw:
        return None
    styled_prompt = (
        f"{clean_kw}, cinematic vertical photography, warm dusk atmospheric lighting, "
        f"high contrast, clean composition, no text, no watermark"
    )
    url = (
        f"https://image.pollinations.ai/prompt/{quote(styled_prompt)}"
        f"?width=1080&height=1920&nologo=true&seed={scene_id * 101}"
    )
    target = output_dir / f"scene_{scene_id}.jpg"
    if download_binary_with_retry(url, target, timeout=35, retries=2):
        return target
    return None


def fetch_visual_for_scene(scene: dict, output_dir: Path, prefer_ai_art: bool = True) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_id = scene["id"]
    keyword = scene.get("visual_keyword") or scene.get("header") or "dark moody aesthetic"

    for ext in (".mp4", ".mov", ".jpg", ".jpeg", ".png", ".webp"):
        existing = output_dir / f"scene_{scene_id}{ext}"
        if is_valid_visual_file(existing):
            return existing

    providers = (
        [fetch_pollinations_vertical_image, fetch_wikimedia_image]
        if prefer_ai_art
        else [fetch_wikimedia_image, fetch_pollinations_vertical_image]
    )
    for provider in providers:
        img_path = provider(keyword, output_dir, scene_id)
        if img_path:
            return img_path
    return None
