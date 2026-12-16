import re
import subprocess
import time
from pathlib import Path
from urllib.parse import quote
import requests

HEADERS = {"User-Agent": "DocumentaryBrollBot/2.0 (contact@example.com)"}
MIN_VALID_BYTES = 25 * 1024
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
        return len(lines) >= 3 and lines[0] == "video" and int(lines[1]) >= 360 and int(lines[2]) >= 360
    except Exception:
        return False


def download_with_retry(url: str, dest_path: Path, timeout: int = 30, retries: int = 2) -> bool:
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
                time.sleep(1.5 * attempt)
    return False


def simplify_queries(keyword: str) -> list[str]:
    clean = re.sub(r"[^\w\s]", " ", keyword.lower()).strip()
    words = [w for w in clean.split() if len(w) > 2]
    queries = []
    if len(words) >= 2:
        queries.append(" ".join(words[:2]))
    if len(words) >= 3:
        queries.append(" ".join(words[-2:]))
    if words:
        queries.append(words[0])
    queries.extend(["nature documentary", "history museum", "earth aerial"])
    # Hapus duplikat dengan mempertahankan urutan
    seen = set()
    return [q for q in queries if not (q in seen or seen.add(q))]


def fetch_wikimedia_video(keyword: str, output_dir: Path, scene_id: int) -> Path | None:
    for query in simplify_queries(keyword):
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"filetype:video {query}",
            "gsrnamespace": 6,
            "gsrlimit": 8,
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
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
                file_url = info.get("url", "")
                size_bytes = info.get("size", 0)
                # Batasi maksimal 25MB agar unduhan di GitHub Actions super cepat
                if not file_url or file_url in USED_URLS or size_bytes > 10 * 1024 * 1024:
                    continue
                ext = ".webm" if file_url.lower().endswith(".webm") else ".mp4"
                target = output_dir / f"scene_{scene_id}{ext}"
                if download_with_retry(file_url, target, timeout=30, retries=1):
                    return target
        except Exception:
            continue
    return None


def fetch_wikimedia_photo(keyword: str, output_dir: Path, scene_id: int) -> Path | None:
    for query in simplify_queries(keyword):
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {query}",
            "gsrnamespace": 6,
            "gsrlimit": 8,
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
            continue
    return None


def fetch_ai_cinematic_photo(keyword: str, output_dir: Path, scene_id: int) -> Path | None:
    clean_kw = re.sub(r"[^\w\s,-]", "", keyword).strip() or "ancient history cinematic"
    prompt = (
        f"{clean_kw}, National Geographic 4k documentary film still, "
        f"dramatic lighting, rich colors, sharp focus, vertical 9:16"
    )
    for model_name in ("flux", "turbo"):
        url = (
            f"https://image.pollinations.ai/prompt/{quote(prompt)}"
            f"?width=1080&height=1920&nologo=true&model={model_name}&seed={scene_id * 911}"
        )
        target = output_dir / f"scene_{scene_id}.jpg"
        if download_with_retry(url, target, timeout=40, retries=1):
            return target
    return None


def fetch_visual_for_scene(scene: dict, output_dir: Path, prefer_ai_art: bool = False) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_id = scene["id"]
    keyword = scene.get("visual_keyword") or "history documentary"

    # Urutan wajib: Video B-Roll MP4/WebM nyata -> Foto Dokumenter AI -> Foto Arsip Wikimedia
    for provider in (fetch_wikimedia_video, fetch_ai_cinematic_photo, fetch_wikimedia_photo):
        media_path = provider(keyword, output_dir, scene_id)
        if media_path:
            print(f"[VISUAL OK] Segmen {scene_id} ({keyword}) -> {media_path.name}")
            return media_path

    print(f"[VISUAL GAGAL] Segmen {scene_id} ({keyword}) tidak menemukan media.")
    return None
