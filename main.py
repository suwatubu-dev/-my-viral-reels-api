import os
import uuid
import subprocess
import requests
import edge_tts
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageDraw

app = FastAPI(title="Viral Reels 4-Scene Fast Generator")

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
        clean_query = prompt.replace("cinematic editorial illustration,", "").replace("dramatic lighting,", "").split(",")[0].strip()
        keywords = " ".join(clean_query.split()[:3]) or "news media"
        try:
            params = {
                "key": PIXABAY_API_KEY,
                "q": keywords,
                "orientation": "vertical",
                "image_type": "all",
                "per_page": 3
            }
            api_endpoint = "https://pixabay.com" + "/api/"
            res = requests.get(api_endpoint, params=params, timeout=10)
            if res.status_code == 200:
                hits = res.json().get("hits", [])
                if hits:
                    img_url = hits[0]["largeImageURL"]
                    img_data = requests.get(img_url, timeout=15).content
                    with open(raw_path, "wb") as f:
                        f.write(img_data)
                    downloaded = True
        except Exception:
            pass

    if downloaded and os.path.exists(raw_path):
        # ปรับขนาดและครอปภาพให้พอดี 720x1280 (9:16) ทันที
        img = Image.open(raw_path).convert("RGB")
        target_w, target_h = 720, 1280
        ratio = max(target_w / img.width, target_h / img.height)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
        left = (img.width - target_w) // 2
        top = (img.height - target_h) // 2
        img = img.crop((left, top, left + target_w, top + target_h))
        img.save(output_path, "JPEG", quality=85)
    else:
        # ภาพพื้นหลังสำรอง
        img = Image.new("RGB", (720, 1280), color=(18, 25, 45))
        draw = ImageDraw.Draw(img)
        for y in range(1280):
            r = int(18 + (y / 1280) * 30)
            g = int(25 + (y / 1280) * 40)
            b = int(45 + (y / 1280) * 75)
            draw.line([(0, y), (720, y)], fill=(r, g, b))
        img.save(output_path, "JPEG", quality=85)

@app.get("/")
def health_check():
    return {"status": "ok", "service": "viral-reels-ffmpeg-fast"}

@app.post("/v1/video/multiscene")
async def create_multiscene_video(req: MultiSceneRequest):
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

            # ใช้ FFmpeg รวมภาพนิ่ง + เสียง เป็นคลิปย่อย (เสร็จใน 1-2 วินาทีต่อฉาก)
            cmd = [
                "ffmpeg", "-y",
                "-loop", "1", "-framerate", "24", "-i", image_path,
                "-i", audio_path,
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage",
                "-c:a", "aac", "-b:a", "128k",
                "-pix_fmt", "yuv420p",
                "-shortest",
                seg_path
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            segment_files.append(seg_path)

        if not segment_files:
            raise HTTPException(status_code=400, detail="No valid scenes provided")

        # รวมคลิปทั้ง 4 ฉากเข้าด้วยกันด้วย FFmpeg concat (ใช้เวลาไม่ถึง 1 วินาที)
        concat_list_path = os.path.join(temp_dir, "list.txt")
        with open(concat_list_path, "w") as f:
            for seg in segment_files:
                f.write(f"file '{seg}'\n")

        output_video_path = os.path.join(temp_dir, "final_reels.mp4")
        concat_cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", concat_list_path,
            "-c", "copy",
            output_video_path
        ]
        subprocess.run(concat_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        return FileResponse(
            output_video_path,
            media_type="video/mp4",
            filename=f"reels_{job_id[:8]}.mp4"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
