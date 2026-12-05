import asyncio
import gc
import os
import shutil
import subprocess
import uuid
import xml.etree.ElementTree as ET
from typing import Optional
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse

import edge_tts
import requests
from bs4 import BeautifulSoup
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from pydantic import BaseModel

app = FastAPI(title="Viral Reels News Image Extractor")

# ต้องตั้งค่าผ่าน environment variable เท่านั้น (ห้าม hardcode key ในโค้ด)
PIXABAY_API_KEY = os.environ.get("PIXABAY_API_KEY", "").strip()

TARGET_W, TARGET_H = 720, 1280

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "th-TH,th;q=0.9,en;q=0.8",
}

# หมายเหตุ: ไม่ใช้ "ads" เฉย ๆ เพราะจะไปบล็อก "uploads" ด้วย
BLOCKED_KEYWORDS = [
    "logo", "icon", "avatar", "sprite", "badge", "button",
    "banner", "/ads/", "/ad/", "ad-", "pixel", "tracking", "1x1",
    "blank.gif", "related", "recommend", "popular", "trending",
    "author", "credit",
]


class MultiSceneRequest(BaseModel):
    topic: str = "สรุปข่าวไวรัล"
    article_url: str = ""
    news_image_url: str = ""
    scene1_text: str
    scene1_prompt: str = ""
    scene1_image_url: str = ""
    scene2_text: str
    scene2_prompt: str = ""
    scene2_image_url: str = ""
    scene3_text: str
    scene3_prompt: str = ""
    scene3_image_url: str = ""
    scene4_text: str
    scene4_prompt: str = ""
    scene4_image_url: str = ""
    voice: str = "th-TH-NiwatNeural"
    rate: str = "+5%"


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------
async def generate_tts(text: str, output_path: str, voice: str, rate: str) -> None:
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    await communicate.save(output_path)


# ---------------------------------------------------------------------------
# Image discovery
# ---------------------------------------------------------------------------
def is_blocked_url(url: str) -> bool:
    lower = url.lower()
    return (
        lower.startswith("data:")
        or lower.endswith(".svg")
        or any(bad in lower for bad in BLOCKED_KEYWORDS)
    )


def extract_images_from_page(page_url: str, max_images: int = 4) -> list:
    found_urls: list = []
    if not page_url:
        return found_urls

    try:
        res = requests.get(
            page_url, headers=BROWSER_HEADERS, timeout=10, allow_redirects=True
        )
        if res.status_code != 200:
            return found_urls

        final_url = res.url or page_url
        # ถูก redirect ไปหน้า consent ของ Google -> ใช้ไม่ได้
        if "consent.google.com" in final_url:
            return found_urls

        soup = BeautifulSoup(res.text, "html.parser")

        def add(url: str) -> bool:
            """เพิ่ม URL ถ้าใช้ได้ คืน True เมื่อครบจำนวนแล้ว"""
            if (
                url.startswith("http")
                and not is_blocked_url(url)
                and url not in found_urls
            ):
                found_urls.append(url)
            return len(found_urls) >= max_images

        # 1) og:image / twitter:image
        wanted = {"og:image", "og:image:url", "twitter:image", "twitter:image:src"}
        for meta in soup.find_all("meta"):
            prop = (meta.get("property") or meta.get("name") or "").lower()
            if prop in wanted:
                content = (meta.get("content") or "").strip()
                if content and add(urljoin(final_url, content)):
                    return found_urls

        # 2) <img> ในเนื้อหาบทความ
        for tag in soup(["script", "style", "footer", "aside", "nav"]):
            tag.decompose()

        container = soup.find("article") or soup
        for img in container.find_all("img"):
            src = (
                img.get("data-src")
                or img.get("data-original")
                or img.get("data-lazy-src")
                or img.get("src")
                or ""
            ).strip()
            if src and add(urljoin(final_url, src)):
                break
    except Exception:
        pass

    return found_urls


def search_related_news_images(topic: str, max_images: int = 4) -> list:
    extra_urls: list = []
    if not topic or max_images <= 0:
        return extra_urls

    try:
        query = quote_plus(topic.strip())
        rss_url = f"https://www.bing.com/news/search?q={query}&format=rss"
        res = requests.get(rss_url, headers=BROWSER_HEADERS, timeout=10)
        if res.status_code != 200:
            return extra_urls

        root = ET.fromstring(res.text)
        for item in root.findall(".//item")[:6]:
            link_el = item.find("link")
            if link_el is None or not link_el.text:
                continue

            news_link = link_el.text.strip()
            # ลิงก์ของ Bing จะเป็น redirect ให้ดึง url ปลายทางออกมา
            if "bing.com" in urlparse(news_link).netloc:
                qs = parse_qs(urlparse(news_link).query)
                if qs.get("url"):
                    news_link = qs["url"][0]

            for img_url in extract_images_from_page(news_link, max_images=1):
                if img_url not in extra_urls:
                    extra_urls.append(img_url)

            if len(extra_urls) >= max_images:
                break
    except Exception:
        pass

    return extra_urls


def download_image_bytes(img_url: str, referer_url: str = "") -> Optional[bytes]:
    if not img_url or not img_url.startswith("http"):
        return None

    headers = dict(BROWSER_HEADERS)
    if referer_url:
        headers["Referer"] = referer_url

    try:
        r = requests.get(img_url, headers=headers, timeout=12, allow_redirects=True)
        content_type = (r.headers.get("Content-Type") or "").lower()
        if (
            r.status_code == 200
            and len(r.content) > 5000
            and "text/html" not in content_type
        ):
            return r.content
    except Exception:
        pass

    return None


# ---------------------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------------------
def fit_blurred_vertical(
    img: Image.Image,
    scene_idx: int = 1,
    is_single_image: bool = False,
    target_w: int = TARGET_W,
    target_h: int = TARGET_H,
) -> Image.Image:
    base_rgb = img.convert("RGB")

    # พื้นหลัง: ขยายเต็มเฟรม + เบลอ + ลดความสว่าง
    bg_ratio = max(target_w / base_rgb.width, target_h / base_rgb.height)
    bg_size = (
        max(1, int(base_rgb.width * bg_ratio)),
        max(1, int(base_rgb.height * bg_ratio)),
    )
    bg = base_rgb.resize(bg_size, Image.Resampling.BILINEAR)
    left = max(0, (bg.width - target_w) // 2)
    top = max(0, (bg.height - target_h) // 2)
    bg = bg.crop((left, top, left + target_w, top + target_h))
    bg = bg.filter(ImageFilter.GaussianBlur(radius=28))
    bg = ImageEnhance.Brightness(bg).enhance(0.65)

    # ภาพหลัก: ถ้ามีรูปเดียว ให้ crop คนละส่วนในแต่ละซีน เพื่อไม่ให้ซ้ำกัน
    fg = base_rgb.copy()
    w, h = fg.size
    if is_single_image and w > 300:
        if scene_idx == 2:
            fg = fg.crop((0, 0, int(w * 0.68), h))
        elif scene_idx == 3:
            fg = fg.crop((int(w * 0.32), 0, w, h))
        elif scene_idx == 4:
            fg = fg.crop((int(w * 0.15), int(h * 0.1), int(w * 0.85), int(h * 0.9)))

    fg_ratio = min(target_w / fg.width, target_h / fg.height)
    fg_size = (
        max(1, int(fg.width * fg_ratio)),
        max(1, int(fg.height * fg_ratio)),
    )
    fg = fg.resize(fg_size, Image.Resampling.LANCZOS)

    bg.paste(fg, ((target_w - fg.width) // 2, (target_h - fg.height) // 2))
    return bg


def make_gradient_fallback(output_path: str) -> None:
    img = Image.new("RGB", (TARGET_W, TARGET_H), color=(18, 25, 45))
    draw = ImageDraw.Draw(img)
    for y in range(0, TARGET_H, 4):
        ratio = y / TARGET_H
        fill = (
            int(18 + ratio * 30),
            int(25 + ratio * 40),
            int(45 + ratio * 75),
        )
        draw.rectangle([(0, y), (TARGET_W, y + 4)], fill=fill)
    img.save(output_path, "JPEG", quality=80)


def fetch_pixabay_image(keywords: str) -> Optional[bytes]:
    if not PIXABAY_API_KEY:
        return None
    try:
        res = requests.get(
            "https://pixabay.com/api/",
            params={
                "key": PIXABAY_API_KEY,
                "q": keywords,
                "image_type": "photo",
                "order": "popular",
                "safesearch": "true",
                "per_page": 3,
            },
            timeout=10,
        )
        if res.status_code == 200:
            hits = res.json().get("hits") or []
            if hits:
                return download_image_bytes(hits[0].get("webformatURL"))
    except Exception:
        pass
    return None


def save_and_fit_image(
    candidate_urls: list,
    referer_url: str,
    fallback_prompt: str,
    output_path: str,
    scene_idx: int = 1,
    is_single_image: bool = False,
) -> None:
    raw_path = output_path + "_raw"
    img_bytes: Optional[bytes] = None

    for url in candidate_urls:
        img_bytes = download_image_bytes(url, referer_url=referer_url)
        if img_bytes:
            break

    if not img_bytes:
        keywords = (fallback_prompt or "").strip() or "news media"
        img_bytes = fetch_pixabay_image(keywords)
        if img_bytes:
            is_single_image = False  # รูปจาก Pixabay ไม่ต้อง crop

    if img_bytes:
        try:
            with open(raw_path, "wb") as f:
                f.write(img_bytes)
            with Image.open(raw_path) as img:
                final_img = fit_blurred_vertical(
                    img, scene_idx=scene_idx, is_single_image=is_single_image
                )
                final_img.save(output_path, "JPEG", quality=85)
            return
        except Exception:
            pass
        finally:
            if os.path.exists(raw_path):
                os.remove(raw_path)

    make_gradient_fallback(output_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def cleanup_dir(path: str) -> None:
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)


def run_ffmpeg(cmd: list) -> None:
    subprocess.run(
        cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def remove_if_exists(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)


def build_image_pool(req: MultiSceneRequest) -> list:
    pool: list = []

    def add(url: str) -> None:
        if url and url.startswith("http") and url not in pool:
            pool.append(url)

    for u in (
        req.scene1_image_url,
        req.scene2_image_url,
        req.scene3_image_url,
        req.scene4_image_url,
        req.news_image_url,
    ):
        add(u)

    if len(pool) < 4 and req.article_url:
        for u in extract_images_from_page(req.article_url, max_images=4):
            add(u)

    if len(pool) < 4 and req.topic:
        for u in search_related_news_images(req.topic, max_images=4 - len(pool)):
            add(u)

    return pool


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def health_check():
    return {"status": "ok", "service": "viral-reels-news-extractor-v5"}


@app.post("/v1/video/multiscene")
async def create_multiscene_video(
    req: MultiSceneRequest, background_tasks: BackgroundTasks
):
    job_id = str(uuid.uuid4())
    temp_dir = f"/tmp/{job_id}"
    os.makedirs(temp_dir, exist_ok=True)

    try:
        # งานที่ใช้ requests (blocking) ให้รันใน thread เพื่อไม่ให้ event loop ค้าง
        pool_urls = await asyncio.to_thread(build_image_pool, req)
        is_single_image = len(pool_urls) == 1

        scenes = [
            (req.scene1_text, req.scene1_image_url, req.scene1_prompt),
            (req.scene2_text, req.scene2_image_url, req.scene2_prompt),
            (req.scene3_text, req.scene3_image_url, req.scene3_prompt),
            (req.scene4_text, req.scene4_image_url, req.scene4_prompt),
        ]

        segment_files: list = []

        for idx, (text, scene_url, prompt) in enumerate(scenes, start=1):
            if not text.strip():
                continue

            audio_path = os.path.join(temp_dir, f"scene_{idx}.mp3")
            image_path = os.path.join(temp_dir, f"scene_{idx}.jpg")
            seg_path = os.path.join(temp_dir, f"seg_{idx}.mp4")

            # ลำดับความสำคัญ: รูปของซีนนั้น -> รูปในพูลตามลำดับ -> รูปที่เหลือ
            candidates: list = []
            if scene_url and scene_url.startswith("http"):
                candidates.append(scene_url)
            if pool_urls:
                candidates.append(pool_urls[(idx - 1) % len(pool_urls)])
                candidates.extend(u for u in pool_urls if u not in candidates)

            await generate_tts(text, audio_path, req.voice, req.rate)

            await asyncio.to_thread(
                save_and_fit_image,
                candidates,
                req.article_url,
                prompt,
                image_path,
                idx,
                is_single_image,
            )

            cmd = [
                "ffmpeg", "-y", "-threads", "1",
                "-loop", "1", "-framerate", "15", "-i", image_path,
                "-i", audio_path,
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage",
                "-c:a", "aac", "-b:a", "96k",
                "-pix_fmt", "yuv420p",
                "-shortest",
                seg_path,
            ]
            await asyncio.to_thread(run_ffmpeg, cmd)
            segment_files.append(seg_path)

            remove_if_exists(image_path)
            remove_if_exists(audio_path)
            gc.collect()

        if not segment_files:
            raise HTTPException(status_code=400, detail="No valid scenes provided")

        concat_list_path = os.path.join(temp_dir, "list.txt")
        with open(concat_list_path, "w", encoding="utf-8") as f:
            for seg in segment_files:
                f.write(f"file '{seg}'\n")

        output_video_path = os.path.join(temp_dir, "final_reels.mp4")
        concat_cmd = [
            "ffmpeg", "-y", "-threads", "1",
            "-f", "concat", "-safe", "0", "-i", concat_list_path,
            "-c", "copy",
            output_video_path,
        ]
        await asyncio.to_thread(run_ffmpeg, concat_cmd)

        background_tasks.add_task(cleanup_dir, temp_dir)
        return FileResponse(
            output_video_path,
            media_type="video/mp4",
            filename=f"reels_{job_id[:8]}.mp4",
        )

    except HTTPException:
        cleanup_dir(temp_dir)
        raise
    except Exception as e:
        cleanup_dir(temp_dir)
        raise HTTPException(status_code=500, detail=str(e))
