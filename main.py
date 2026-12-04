import os
import gc
import uuid
import random
import shutil
import subprocess
import requests
import edge_tts
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageDraw

app = FastAPI(title="Viral Reels News Image Extractor")

PIXABAY_API_KEY = os.environ.get("PIXABAY_API_KEY", "58982909-57ea983ca91fc47891679228e").strip()

class MultiSceneRequest(BaseModel):
    topic: str = "สรุปข่าวไวรัล"
    article_url: str = ""
    scene1_text: str
    scene1_prompt: str
    scene2_text: str
    scene2_prompt: str
    scene3_text: str
    scene3_prompt: str
    scene4_text: str
    scene4_prompt: str
    voice: str = "th-TH-NiwatNeural"
    rate: str = "+5%"

async def generate_tts(text: str, output_path: str, voice: str, rate: str):
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    await communicate.save(output_path)

def extract_images_from_news(article_url: str) -> list:
    """ตามลิงก์ Google News ไปยังเว็บข่าวจริง และดึง URL รูปภาพปก/รูปในข่าว"""
    found_urls = []
    if not article_url:
        return found_urls
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        }
        # ตาม Redirect ของ Google News ไปยังเว็บต้นทาง
        res = requests.get(article_url, headers=headers, timeout=12, allow_redirects=True)
        if res.status_code == 200:
            soup = BeautifulSoup(res.text, "html.parser")
            
            # 1. ดึงรูปปกหลัก (og:image)
            og_img = soup.find("meta", property="og:image")
            if og_img and og_img.get("content"):
                found_urls.append(og_img["content"])
                
            # 2. ดึงรูปภาพประกอบอื่นๆ ในหน้าข่าว (กรองเอาเฉพาะรูปขนาดใหญ่ ไม่เอาไอคอน)
            for img in soup.find_all("img"):
                src = img.get("src") or img.get("data-src") or ""
                if src.startswith("http") and any(ext in src.lower() for ext in [".jpg", ".jpeg", ".png", ".webp"]):
                    if not any(bad in src.lower() for bad in ["logo", "icon", "avatar", "banner", "ads", "1x1"]):
                        if src not in found_urls:
                            found_urls.append(src)
                if len(found_urls) >= 4:
                    break
    except Exception:
        pass
    return found_urls

def save_and_fit_image(img_url: str, fallback_prompt: str, output_path: str):
    raw_path = output_path + "_raw.jpg"
    downloaded = False
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1. ลองโหลดรูปจริงจากเว็บข่าวก่อน
    if img_url:
        try:
            r = requests.get(img_url, headers=headers, timeout=12)
            if r.status_code == 200 and len(r.content) > 5000:
                with open(raw_path, "wb") as f:
                    f.write(r.content)
                downloaded = True
        except Exception:
            pass

    # 2. ถ้าโหลดรูปข่าวไม่ได้ ให้ใช้ Pixabay สำรอง
    if not downloaded and PIXABAY_API_KEY:
        keywords = fallback_prompt.strip() or "news media"
        try:
            api_endpoint = "https://pixabay.com" + "/api/"
            params = {"key": PIXABAY_API_KEY, "q": keywords, "image_type": "photo", "order": "popular", "per_page": 3}
            res = requests.get(api_endpoint, params=params, timeout=10)
            if res.status_code == 200 and res.json().get("hits"):
                p_url = res.json()["hits"][0].get("webformatURL")
                r = requests.get(p_url, timeout=12)
                if r.status_code == 200:
                    with open(raw_path, "wb") as f:
                        f.write(r.content)
                    downloaded = True
        except Exception:
            pass

    # 3. ครอปภาพให้พอดีแนวตั้ง 720x1280
    if downloaded and os.path.exists(raw_path):
        try:
            with Image.open(raw_path) as img:
                img = img.convert("RGB")
                target_w, target_h = 720, 1280
                ratio = max(target_w / img.width, target_h / img.height)
                new_size = (int(img.width * ratio), int(img.height * ratio))
                img = img.resize(new_size, Image.Resampling.BILINEAR)
                left = (img.width - target_w) // 2
                top = (img.height - target_h) // 2
                img = img.crop((left, top, left + target_w, top + target_h))
                img.save(output_path, "JPEG", quality=85)
                return
        except Exception:
            pass
        finally:
            if os.path.exists(raw_path):
                os.remove(raw_path)

    # 4. ภาพพื้นหลังสำรองขั้นสุดท้าย
    img = Image.new("RGB", (720, 1280), color=(18, 25, 45))
    img.save(output_path, "JPEG", quality=80)
    gc.collect()

def cleanup_dir(path: str):
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)

@app.get("/")
def health_check():
    return {"status": "ok", "service": "viral-reels-news-scraper"}

@app.post("/v1/video/multiscene")
async def create_multiscene_video(req: MultiSceneRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    temp_dir = f"/tmp/{job_id}"
    os.makedirs(temp_dir, exist_ok=True)

    # ดึงลิสต์รูปภาพจริงจากเว็บข่าวต้นทาง
    news_images = extract_images_from_news(req.article_url)

    scenes = [
        (req.scene1_text, req.scene1_prompt),
        (req.scene2_text, req.scene2_prompt),
        (req.scene3_text, req.scene3_prompt),
        (req.scene4_text, req.scene4_prompt),
    ]

    segment_files = []
    try:
        for idx, (text, prompt) in enumerate(scenes, start=1):
            if not text.strip():
                continue

            audio_path = os.path.join(temp_dir, f"scene_{idx}.mp3")
            image_path = os.path.join(temp_dir, f"scene_{idx}.jpg")
            seg_path = os.path.join(temp_dir, f"seg_{idx}.mp4")

            # เลือกรูปจากข่าวตามลำดับฉาก (ถ้ามีรูปเดียวให้ใช้รูปปกซ้ำได้)
            target_img_url = ""
            if news_images:
                target_img_url = news_images[(idx - 1) % len(news_images)]

            await generate_tts(text, audio_path, req.voice, req.rate)
            save_and_fit_image(target_img_url, prompt, image_path)

            cmd = [
                "ffmpeg", "-y", "-threads", "1",
                "-loop", "1", "-framerate", "15", "-i", image_path,
                "-i", audio_path,
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage",
                "-c:a", "aac", "-b:a", "96k",
                "-pix_fmt", "yuv420p",
                "-shortest",
                seg_path
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            segment_files.append(seg_path)

            if os.path.exists(image_path): os.remove(image_path)
            if os.path.exists(audio_path): os.remove(audio_path)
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
            output_video_path
        ]
        subprocess.run(concat_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        background_tasks.add_task(cleanup_dir, temp_dir)

        return FileResponse(
            output_video_path,
            media_type="video/mp4",
            filename=f"reels_{job_id[:8]}.mp4"
        )

    except Exception as e:
        cleanup_dir(temp_dir)
        raise HTTPException(status_code=500, detail=str(e))
