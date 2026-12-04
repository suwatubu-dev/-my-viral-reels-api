import os
import uuid
import asyncio
import requests
import edge_tts
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageDraw
from moviepy.editor import ImageClip, AudioFileClip, concatenate_videoclips

app = FastAPI(title="Viral Reels 4-Scene Video Generator")

PIXABAY_API_KEY = os.environ.get("PIXABAY_API_KEY", "58982909-57ea983ca91fc47891679228e")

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

def download_image(prompt: str, output_path: str):
    # คัดเอาคีย์เวิร์ดภาษาอังกฤษ 3-4 คำแรกไปค้นหาภาพแนวตั้งใน Pixabay
    clean_query = prompt.replace("cinematic editorial illustration,", "").replace("dramatic lighting,", "").split(",")[0].strip()
    keywords = " ".join(clean_query.split()[:4]) or "news social media"

    try:
        params = {
            "key": PIXABAY_API_KEY,
            "q": keywords,
            "orientation": "vertical",
            "image_type": "all",
            "per_page": 3
        }
        res = requests.get("https://pixabay.com", params=params, timeout=15)
        if res.status_code == 200:
            hits = res.json().get("hits", [])
            if hits:
                img_url = hits[0]["largeImageURL"]
                img_data = requests.get(img_url, timeout=30).content
                with open(output_path, "wb") as f:
                    f.write(img_data)
                return
    except Exception:
        pass

    # ระบบสำรอง: หากค้นหาคีย์เวิร์ดไม่เจอ ให้สร้างภาพพื้นหลังกราเดียนต์แนวตั้ง (กัน Error 100%)
    img = Image.new("RGB", (720, 1280), color=(18, 25, 45))
    draw = ImageDraw.Draw(img)
    for y in range(1280):
        r = int(18 + (y / 1280) * 30)
        g = int(25 + (y / 1280) * 40)
        b = int(45 + (y / 1280) * 75)
        draw.line([(0, y), (720, y)], fill=(r, g, b))
    img.save(output_path, "JPEG")

@app.get("/")
def health_check():
    return {"status": "ok", "service": "viral-reels-4scene-pixabay"}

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

    clips = []
    try:
        for idx, (text, prompt) in enumerate(scenes, start=1):
            if not text.strip():
                continue
            
            audio_path = os.path.join(temp_dir, f"scene_{idx}.mp3")
            image_path = os.path.join(temp_dir, f"scene_{idx}.jpg")

            await generate_tts(text, audio_path, req.voice, req.rate)
            download_image(prompt, image_path)

            audio_clip = AudioFileClip(audio_path)
            duration = audio_clip.duration + 0.3
            
            img_clip = (
                ImageClip(image_path)
                .set_duration(duration)
                .resize(height=1280)
                .set_position("center")
                .resize(lambda t: 1 + 0.04 * (t / duration))
            )
            img_clip = img_clip.set_audio(audio_clip)
            clips.append(img_clip)

        if not clips:
            raise HTTPException(status_code=400, detail="No valid scenes provided")

        final_video = concatenate_videoclips(clips, method="compose")
        output_video_path = os.path.join(temp_dir, "final_reels.mp4")
        
        final_video.write_videofile(
            output_video_path,
            fps=24,
            codec="libx264",
            audio_codec="aac",
            threads=2,
            preset="ultrafast"
        )

        for c in clips:
            c.close()
        final_video.close()

        return FileResponse(
            output_video_path,
            media_type="video/mp4",
            filename=f"reels_{job_id[:8]}.mp4"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
