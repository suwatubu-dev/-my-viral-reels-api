import os
import uuid
import asyncio
import urllib.parse
import requests
import edge_tts
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from moviepy.editor import ImageClip, AudioFileClip, concatenate_videoclips

app = FastAPI(title="Viral Reels 4-Scene Video Generator")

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
    encoded_prompt = urllib.parse.quote(prompt)
    base_url = "https://image." + "pollinations.ai" + "/prompt/"
    url = base_url + encoded_prompt + "?width=720&height=1280&nologo=true&model=flux"
    response = requests.get(url, timeout=60)
    if response.status_code == 200:
        with open(output_path, "wb") as f:
            f.write(response.content)
    else:
        raise Exception(f"Failed to generate image: {response.status_code}")

@app.get("/")
def health_check():
    return {"status": "ok", "service": "viral-reels-4scene-v1"}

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
