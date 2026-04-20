# -*- coding: utf-8 -*-
"""
server.py
---------
Two-phase photo booth server.

Phase 1 — Portrait:
  POST /process_portrait  { image: base64, duration: int }
  → Captions the person's face with BLIP, generates ambient base music
    via Stability AI text-to-audio, saves both assets, returns JSON.

Phase 2 — Painting:
  POST /process_painting  { image: base64, base_audio: base64, duration: int }
  → Captions the painting with BLIP, uses that caption + the base audio to
    generate a harmonic layer via Stability AI audio-to-audio, saves both
    assets, returns JSON.

Saves:
  ./photos/portrait_<timestamp>.jpg
  ./photos/painting_<timestamp>.jpg
  ./music/base_<timestamp>.mp3
  ./music/harmony_<timestamp>.mp3

Requirements:
    pip install flask requests transformers pillow accelerate torch

Usage:
    python server.py
    → open http://localhost:5000
"""

import os
import sys
import base64
import time
import requests
import torch
from io import BytesIO
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image

app = Flask(__name__, static_folder=".")

# ── Directories ────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
MUSIC_DIR       = BASE_DIR / "music"
PHOTOS_DIR      = BASE_DIR / "photos"
BLIP_DIR        = BASE_DIR / "blip_caption"
MUSIC_DIR.mkdir(exist_ok=True)
PHOTOS_DIR.mkdir(exist_ok=True)
BLIP_DIR.mkdir(exist_ok=True)

# ── API KEY ────────────────────────────────────────────────────────────────────
def get_api_key() -> str:
    key = os.environ.get("STABILITY_API_KEY", "")
    if not key:
        key = input("Enter your Stability AI API key: ").strip()
    return key

API_KEY: str = ""

# ── BLIP model (lazy-loaded once) ──────────────────────────────────────────────
_blip_processor = None
_blip_model     = None

def load_blip():
    global _blip_processor, _blip_model
    if _blip_model is None:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        print("🧠  Loading BLIP model (first run downloads ~900 MB)…")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float16 if device == "cuda" else torch.float32
        _blip_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-large"
        )
        _blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-large",
            torch_dtype=dtype,
        ).to(device)
        print(f"✅  BLIP loaded on {device}")
    return _blip_processor, _blip_model


def caption_image_bytes(image_bytes: bytes) -> str:
    processor, model = load_blip()
    device = next(model.parameters()).device
    image  = Image.open(BytesIO(image_bytes)).convert("RGB")
    inputs = processor(images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60)
    caption = processor.decode(out[0], skip_special_tokens=True)
    print(f"📝  Caption: {caption}")
    return caption


# ── Prompt builder ─────────────────────────────────────────────────────────────
def portrait_prompt(caption: str) -> str:
    return (
        f"atmospheric soundtrack inspired by a portrait of {caption}, "
        "ambient, distant, immersive, cinematic sound design, slow evolving textures"
    )

def painting_prompt(caption: str) -> str:
    return (
        f"harmonic layer inspired by a painting of {caption}, "
        "ethereal, melodic, gentle, complementary harmony, soft overtones"
    )


# ── Stability AI — text-to-audio ───────────────────────────────────────────────
def generate_base_audio(prompt: str, duration: int = 20) -> bytes:
    print(f"🎶  Generating base audio ({duration}s) …")
    url = "https://api.stability.ai/v2beta/audio/stable-audio-2/text-to-audio"
    resp = requests.post(
        url,
        headers={
            "authorization": f"Bearer {API_KEY}",
            "accept": "audio/*",
        },
        files={"none": ""},
        data={
            "prompt": prompt,
            "duration": duration,
            "output_format": "mp3",
            "model": "stable-audio-2.5",
            "steps": 4,
        },
        timeout=120,
    )
    if resp.status_code == 200:
        print("✅  Base audio generated.")
        return resp.content
    raise RuntimeError(f"Stability API error {resp.status_code}: {resp.text}")


# ── Stability AI — audio-to-audio (harmony layer) ─────────────────────────────
def generate_harmony_audio(
    prompt: str,
    base_audio_bytes: bytes,
    duration: int = 20,
    strength: float = 0.65,
) -> bytes:
    """
    Uses the audio-to-audio endpoint with the base portrait music as seed.
    strength=0.65 → keeps the original feel but weaves in new harmonic content.
    """
    print(f"🎵  Generating harmony layer ({duration}s, strength={strength}) …")
    url = "https://api.stability.ai/v2beta/audio/stable-audio-2/audio-to-audio"
    resp = requests.post(
        url,
        headers={
            "authorization": f"Bearer {API_KEY}",
            "accept": "audio/*",
        },
        files={
            "audio": ("base.mp3", base_audio_bytes, "audio/mpeg"),
        },
        data={
            "prompt": prompt,
            "duration": duration,
            "output_format": "mp3",
            "model": "stable-audio-2.5",
            "steps": 4,
            "strength": strength,
        },
        timeout=120,
    )
    if resp.status_code == 200:
        print("✅  Harmony layer generated.")
        return resp.content
    raise RuntimeError(f"Stability API error {resp.status_code}: {resp.text}")


# ── Save helpers ───────────────────────────────────────────────────────────────
def save_photo(image_bytes: bytes, prefix: str) -> Path:
    ts   = int(time.time())
    path = PHOTOS_DIR / f"{prefix}_{ts}.jpg"
    with open(path, "wb") as f:
        f.write(image_bytes)
    # Verify the image is readable and print its dimensions
    try:
        from PIL import Image as PILImage
        from io import BytesIO
        img = PILImage.open(BytesIO(image_bytes))
        print(f"📸  Saved photo → {path}  [{img.size[0]}x{img.size[1]} {img.mode}]")
    except Exception as e:
        print(f"📸  Saved photo → {path}  ⚠️ PIL could not read it: {e}")
    return path


def save_audio(audio_bytes: bytes, prefix: str) -> Path:
    ts   = int(time.time())
    path = MUSIC_DIR / f"{prefix}_{ts}.mp3"
    with open(path, "wb") as f:
        f.write(audio_bytes)
    print(f"🎧  Saved audio → {path}")
    return path


def save_caption(caption: str, prefix: str) -> Path:
    ts   = int(time.time())
    path = BLIP_DIR / f"{prefix}_{ts}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(caption)
    print(f"📄  Saved caption → {path}")
    return path


def decode_image(b64_str: str) -> bytes:
    """Strip data-URL prefix if present, then decode."""
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    return base64.b64decode(b64_str)


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/process_portrait", methods=["POST"])
def process_portrait():
    """
    Receives a portrait photo.
    1. Captions it with BLIP.
    2. Generates ambient base music with text-to-audio.
    3. Returns { caption, audio (base64) }.
    """
    try:
        data      = request.get_json()
        img_bytes = decode_image(data.get("image", ""))
        duration  = int(data.get("duration", 20))

        print(f"📷  Portrait received: {len(img_bytes)} bytes")
        # Save raw bytes to confirm image is valid before BLIP
        save_photo(img_bytes, "portrait")
        caption     = caption_image_bytes(img_bytes)
        save_caption(caption, "portrait")
        prompt      = portrait_prompt(caption)
        audio_bytes = generate_base_audio(prompt, duration=duration)
        save_audio(audio_bytes, "base")

        return jsonify({
            "caption": caption,
            "prompt":  prompt,
            "audio":   base64.b64encode(audio_bytes).decode("utf-8"),
        })

    except Exception as e:
        print(f"❌  /process_portrait error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/process_painting", methods=["POST"])
def process_painting():
    """
    Receives a painting photo + the base audio from phase 1.
    1. Captions the painting with BLIP.
    2. Uses audio-to-audio to weave a harmonic layer on top of the base music.
    3. Returns { caption, audio (base64) }.
    """
    try:
        data           = request.get_json()
        img_bytes      = decode_image(data.get("image", ""))
        base_audio_b64 = data.get("base_audio", "")
        duration       = int(data.get("duration", 20))

        print(f"🖼️  Painting received: {len(img_bytes)} bytes")

        # Decode the base audio that was sent back from the client
        if "," in base_audio_b64:
            base_audio_b64 = base_audio_b64.split(",", 1)[1]
        base_audio_bytes = base64.b64decode(base_audio_b64)

        save_photo(img_bytes, "painting")
        caption      = caption_image_bytes(img_bytes)
        save_caption(caption, "painting")
        prompt       = painting_prompt(caption)
        harmony_bytes = generate_harmony_audio(
            prompt,
            base_audio_bytes,
            duration=duration,
            strength=0.65,
        )
        save_audio(harmony_bytes, "harmony")

        return jsonify({
            "caption": caption,
            "prompt":  prompt,
            "audio":   base64.b64encode(harmony_bytes).decode("utf-8"),
        })

    except Exception as e:
        print(f"❌  /process_painting error: {e}")
        return jsonify({"error": str(e)}), 500


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    API_KEY = get_api_key()
    print(f"\n🚀  Starting server at http://localhost:5000")
    print(f"    Photos   will be saved to: {PHOTOS_DIR}")
    print(f"    Music    will be saved to: {MUSIC_DIR}")
    print(f"    Captions will be saved to: {BLIP_DIR}\n")
    app.run(host="0.0.0.0", port=5000, debug=False)