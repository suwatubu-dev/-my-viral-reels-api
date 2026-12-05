import os
import gc
import uuid
import shutil
import subprocess
from urllib.parse import urljoin, quote_plus, urlparse, parse_qs
import xml.etree.ElementTree as ET
import requests
import edge_tts
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw

app = FastAPI(title="Viral Reels News Image Extractor")

PIXABAY_API_KEY = os.environ.get(
    "PIXABAY_API_KEY", "58982909-57ea983ca91fc47891679228e"
).strip()

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "th-TH,th;q=0.9,en;q=0.8",
}

BLOCKED_KEYWORDS = [
    "logo", "icon", "avatar", "sprite", "badge", "button",
    "banner", "ads", "ad-", "pixel", "tracking", "1x1",
    "blank.gif", "related", "recommend", "popular", "trending",
    "author", "credit", "https://fsanook.com", "https://fsanook.com"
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


async def generate_tts(text: str, output_path: str, voice: str, rate: str):
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    await communicate.save(output_path)


def is_blocked_url(url: str) -> bool:
    lower = url.lower()
    return lower.startswith("data:") or lower.endswith(".svg") or any(
        bad in lower for bad in BLOCKED_KEYWORDS
    )


def extract_images_from_page(page_url: str, max_images: int = 4) -> list:
    found_urls = []
    if not page_url:
        return found_urls
    try:
        res = requests.get(
            page_url, headers=BROWSER_HEADERS, timeout=10, allow_redirects=True
        )
        if res.status_code != 200:
            return found_urls

        final_url = res.url or page_url
        if "https://google.com" in final_url:
            return found_urls

        soup = BeautifulSoup(res.text, "html.parser")

        for meta in soup.find_all("meta"):
            prop = (meta.get("property") or meta.get("name") or "").lower()
            if prop in ("og:image", "og:image:url", "twitter:image", "twitter:image:src"):
                content = (meta.get("content") or "").strip()
                full_url = urljoin(final_url, content)
                if (
                    full_url.startswith("http")
                    and not is_blocked_url(full_url)
                    and full_url not in found_urls
                ):
                    found_urls.append(full_url)
                    if len(found_urls) >= max_images:
                        return found_urls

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
            if not src:
                continue
            full_url = urljoin(final_url, src)
            if (
                full_url.startswith("http")
                and not is_blocked_url(full_url)
                and full_url not in found_urls
            ):
                found_urls.append(full_url)
            if len(found_urls) >= max_images:
                break
    except Exception:
        pass
    return found_urls


def search_related_news_images(topic: str, max_images: int = 4) -> list:
    extra_urls = []
    if not topic or max_images <= 0:
        return extra_urls

    try:
        query = quote_plus(topic.strip())
        rss_url = f"https://bing.com{query}&format=rss"
        res = requests.get(rss_url, headers=BROWSER_HEADERS, timeout=10)
        if res.status_code != 200:
            return extra_urls

        root = ET.fromstring(res.text)
        items = root.findall(".//item")[:6]

        for item in items:
            link_el = item.find("link")
            if link_el is None or not link_el.text:
                continue

            news_link = link_el.text.strip()
            if "https://bing.com" in news_link:
                qs = parse_qs(urlparse(news_link).query)
                if "url" in qs and qs["url"]:
                    news_link = qs["url"][0]

            page_imgs = extract_images_from_page(news_link, max_images=1)
            for img_url in page_imgs:
                if img_url not in extra_urls:
                    extra_urls.append(img_url)

            if len(extra_urls) >= max_images:
                break
    except Exception:
        pass

    return extra_urls


def download_image_bytes(img_url: str, referer_url: str = "") -> bytes | None:
    if not img_url or not img_url.startswith("http"):
        return None
    headers = dict(BROWSER_HEADERS)
    if referer_url:
        headers["Referer"] = referer_url
    try:
        r = requests.get(img_url, headers=headers, timeout=12, allow_redirects=True)
        content_type = (r.headers.get("Content-Type") or "").lower()
        if r.status_code == 200 and len(r.content) > 5000 and "text/html" not in content_type:
            return r.content
    except Exception:
        pass
    return None


def fit_blurred_vertical(
    img: Image.Image,
    scene_idx: int = 1,
    is_single_image: bool = False,
    target_w: int = 720,
    target_h: int = 1280,
) -> Image.Image:
    base_rgb = img.convert("RGB")

    bg_ratio = max(target_w / base_rgb.width, target_h / base_rgb.height)
    bg_size = (
        max(1, int(base_rgb.width * bg_ratio)),
        max(1, int(base_rgb.height * bg_ratio)),
    )
    bg = base_rgb.resize(bg_size, Image.Resampling.BILINEAR)
    bg_left = max(0, (bg.width - target_w) // 2)
    bg_top = max(0, (bg.height - target_h) // 2)
    bg = bg.crop((bg_left, bg_top, bg_left + target_w, bg_top + target_h))
    bg = bg.filter(ImageFilter.GaussianBlur(radius=28))
    bg = ImageEnhance.Brightness(bg).enhance(0.65)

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

    paste_x = (target_w - fg.width) // 2
    paste_y = (target_h - fg.height) // 2
    bg.paste(fg, (paste_x, paste_y))

    return bg


def save_and_fit_image(
    candidate_urls: list,
    referer_url: str,
    fallback_prompt: str,
    output_path: str,
    scene_idx: int = 1,
    is_single_image: bool = False,
):
    raw_path = output_path + "_raw"
    img_bytes = None

    for url in candidate_urls:
        img_bytes = download_image_bytes(url, referer_url=referer_url)
        if img_bytes:
            break

    if not img_bytes and PIXABAY_API_KEY:
        keywords = (fallback_prompt or "").strip() or "news media"
        try:
            api_endpoint = "https://pixabay.com" + "/api/"
            params = {
                "key": PIXABAY_API_KEY,
                "q": keywords,
                "image_type": "photo",
                "order": "popular",
                "safesearch": "true",
                "per_page": 3,
            }
            res = requests.get(api_endpoint, params=params, timeout=10)
            if res.status_code == 200 and res.json().get("hits"):
                p_url = res.json()["hits"][0].get("webformatURL")
                img_bytes = download_image_bytes(p_url)
                is_single_image = False
        except Exception:
            pass

    if img_bytes:
        try:
            with open(raw_path, "wb") as f:
                f.write(img_bytes)
            with Image.open(raw_path) as img:
                final_img = fit_blurred_vertical(
                    img,
                    scene_idx=scene_idx,
                    is_single_image=is_single_image,
                )
                final_img.save(output_path, "JPEG", quality=85)
            return
        except Exception:
            pass
        finally:
            if os.path.exists(raw_path):
                os.remove(raw_path)

    img = Image.new("RGB", (720, 1280), color=(18, 25, 45))
    draw = ImageDraw.Draw(img)
    for y in range(0, 1280, 4):
        r = int(18 + (y / 1280) * 30)
        g = int(25 + (y / 1280) * 40)
        b = int(45 + (y / 1280) * 75)
        draw.rectangle([(0, y), (720, y + 4)], fill=(r, g, b))
    img.save(output_path, "JPEG", quality=80)


def cleanup_dir(path: str):
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)


@app.get("/")
def health_check():
    return {"status": "ok", "service": "viral-reels-news-extractor-v5"}


@app.post("/v1/video/multiscene")
async def create_multiscene_video(req: MultiSceneRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    temp_dir = f"/tmp/{job_id}"
    os.makedirs(temp_dir, exist_ok=True)

    pool_urls = []
    for u in [
        req.scene1_image_url,
        req.scene2_image_url,
req.scene3_image_url,
req.scene4_image_url,
req.news_image_url,
]:
if u and u.startswith("http") and u not in pool_urls:
pool_urls.append(u)
if len(pool_urls) < 4 and req.article_url:
for u in extract_images_from_page(req.article_url, max_images=4):
if u not in pool_urls:
pool_urls.append(u)
if len(pool_urls) < 4 and req.topic:
for u in search_related_news_images(req.topic, max_images=4 - len(pool_urls)):
if u not in pool_urls:
pool_urls.append(u)
is_single_image = len(pool_urls) == 1
scenes = [
(req.scene1_text, req.scene1_image_url, req.scene1_prompt),
(req.scene2_text, req.scene2_image_url, req.scene2_prompt),
(req.scene3_text, req.scene3_image_url, req.scene3_prompt),
(req.scene4_text, req.scene4_image_url, req.scene4_prompt),
]
segment_files = []
try:
for idx, (text, scene_url, prompt) in enumerate(scenes, start=1):
if not text.strip():
continue
audio_path = os.path.join(temp_dir, f"scene_{idx}.mp3")
image_path = os.path.join(temp_dir, f"scene_{idx}.jpg")
seg_path = os.path.join(temp_dir, f"seg_{idx}.mp4")
candidates = []
if scene_url and scene_url.startswith("http"):
candidates.append(scene_url)
if pool_urls:
candidates.append(pool_urls[(idx - 1) % len(pool_urls)])
for u in pool_urls:
if u not in candidates:
candidates.append(u)
await generate_tts(text, audio_path, req.voice, req.rate)
save_and_fit_image(
candidate_urls=candidates,
referer_url=req.article_url,
fallback_prompt=prompt,
output_path=image_path,
scene_idx=idx,
is_single_image=is_single_image,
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
subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
segment_files.append(seg_path)
if os.path.exists(image_path):
os.remove(image_path)
if os.path.exists(audio_path):
os.remove(audio_path)
gc.collect()
if not segment_files:
raise HTTPException(status_code=400, detail="No valid scenes provided")
concat_list_path = os.path.join(temp_dir, "list.txt")
with open(concat_list_path, "w") as f:
for seg in segment_files:
f.write(f"file '{seg}'\n")
output_video_path = os.path.join(temp_dir, "final_reels.mp4")
concat_cmd = [
"ffmpeg", "-y", "-threads", "1",
"-f", "concat", "-safe", "0", "-i", concat_list_path,
"-c", "copy",
output_video_path,
]
subprocess.run(concat_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
background_tasks.add_task(cleanup_dir, temp_dir)
return FileResponse(
output_video_path,
media_type="video/mp4",
filename=f"reels_{job_id[:8]}.mp4",
)
except Exception as e:
cleanup_dir(temp_dir)
raise HTTPException(status_code=500, detail=str(e))
