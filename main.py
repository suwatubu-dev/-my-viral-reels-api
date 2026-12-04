import os
import gc
import uuid
import random
import shutil
import subprocess
import requests
import edge_tts
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageDraw

app = FastAPI(title="Viral Reels 4-Scene Low-RAM Generator")

PIXABAY_API_KEY = os.environ.get("PIXABAY_API_KEY", "58982909-57ea983ca91fc47891679228e").strip()

class MultiSceneRequest(BaseModel):
    topic: str = "สรุปข่าวไวรัล"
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

def download_and_fit_image(prompt: str, output_path: str):
    raw_path = output_path + "_raw.jpg"
    downloaded = False

    if PIXABAY_API_KEY:
        keywords = prompt.strip() or "news media"
        try:
            api_endpoint = "https://pixabay.com" + "/api/"
            params = {
                "key": PIXABAY_API_KEY,
                "q": keywords,
                "image_type": "photo",
                "per_page": 5
            }
            res = requests.get(api_endpoint, params=params, timeout=10)
            if res.status_code == 200:
                hits = res.json().get("hits", [])
                if hits:
                    chosen = random.choice(hits)
                    img_url = chosen.get("webformatURL") or chosen.get("largeImageURL")
                    img_data = requests.get(img_url, timeout=15).content
                    with open(raw_path, "wb") as f:
                        f.write(img_data)
                    downloaded = True
        except Exception:
            pass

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
                img.save(output_path, "JPEG", quality=80)
        finally:
            if os.path.exists(raw_path):
                os.remove(raw_path)
    else:
        img = Image.new("RGB", (720, 1280), color=(18, 25, 45))
        draw = ImageDraw.Draw(img)
        for y in range(0, 1280, 4):
            r = int(18 + (y / 1280) * 30)
            g = int(25 + (y / 1280) * 40)
            b = int(45 + (y / 1280) * 75)
            draw.rectangle([(0, y), (720, y + 4)], fill=(r, g, b))
        img.save(output_path, "JPEG", quality=80)
    gc.collect()

def cleanup_dir(path: str):
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)

@app.get("/")
def health_check():
    return {"status": "ok", "service": "viral-reels-low-ram-v2"}

@app.post("/v1/video/multiscene")
async def create_multiscene_video(req: MultiSceneRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    temp_dir = f"/tmp/{job_id}"
    os.makedirs(temp_dir, exist_ok=True)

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

            await generate_tts(text, audio_path, req.voice, req.rate)
            download_and_fit_image(prompt, image_path)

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

            # ลบไฟล์ต้นฉบับของฉากนี้ทันทีเพื่อคืนหน่วยความจำ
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
            output_video_path
        ]
        subprocess.run(concat_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # ลบโฟลเดอร์ชั่วคราวอัตโนมัติหลังจากส่งไฟล์วิดีโอเสร็จ
        background_tasks.add_task(cleanup_dir, temp_dir)

        return FileResponse(
            output_video_path,
            media_type="video/mp4",
            filename=f"reels_{job_id[:8]}.mp4"
        )

    except Exception as e:
        cleanup_dir(temp_dir)
        raise HTTPException(status_code=500, detail=str(e))
