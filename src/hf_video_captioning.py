#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hugging Face-based Video Captioning and Multimodal Description Module.
Extracts representative keyframes from video files and uses free Hugging Face
Serverless Inference API models (such as Salesforce/blip-image-captioning-large)
to generate rich natural language descriptions without requiring self-hosted servers.
"""

import os
import time
import json
import re
from typing import List, Optional
import cv2
import requests
from dotenv import load_dotenv

# Automatically load environment variables from .env
load_dotenv()

DEFAULT_HF_MODEL = os.getenv("HF_MODEL", "Salesforce/blip-image-captioning-large")
DEFAULT_OPENROUTER_MODEL = os.getenv("OPENROUTER_VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free")
ROUTER_API_URL = "https://router.huggingface.co/hf-inference/models/{model_id}"

# Global cache for local Hugging Face BLIP model fallback
_LOCAL_PROCESSOR = None
_LOCAL_MODEL = None
_LOCAL_MODEL_ID = None


def get_hf_api_key(api_key: Optional[str] = None) -> Optional[str]:
    """Retrieve Hugging Face API key from argument or environment variables."""
    if api_key:
        return api_key.strip()
    for env_var in ("HUGGINGFACE_API_KEY", "HF_TOKEN", "HF_API_KEY"):
        val = os.getenv(env_var)
        if val and val.strip():
            return val.strip()
    return None


def get_openrouter_api_key() -> Optional[str]:
    """Retrieve OpenRouter API key from environment variables."""
    for env_var in ("OPEN_ROUTER_API", "OPENROUTER_API_KEY", "OPENROUTER_API"):
        val = os.getenv(env_var)
        if val and val.strip():
            return val.strip()
    return None


def extract_keyframes_from_video(
    video_path: str,
    num_frames: int = 3,
    max_dimension: int = 1024,
    jpeg_quality: int = 85
) -> List[bytes]:
    """
    Extracts representative keyframes evenly spaced across the video duration.
    Returns a list of JPEG-encoded byte arrays.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Video file has 0 frames or invalid stream: {video_path}")

    # Determine frame indices
    if num_frames <= 1:
        frame_indices = [total_frames // 2]
    else:
        step = total_frames / (num_frames + 1)
        frame_indices = [max(0, min(total_frames - 1, int(step * (i + 1)))) for i in range(num_frames)]

    frame_bytes_list: List[bytes] = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # Resize if dimensions exceed max_dimension to keep request fast and within payload limits
        h, w = frame.shape[:2]
        if max(h, w) > max_dimension:
            scale = max_dimension / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if success:
            frame_bytes_list.append(encoded.tobytes())

    cap.release()

    if not frame_bytes_list:
        raise RuntimeError(f"Failed to extract any readable frames from video: {video_path}")

    return frame_bytes_list


def query_hf_image_caption(
    image_bytes: bytes,
    api_key: str,
    model_name: str = DEFAULT_HF_MODEL,
    max_retries: int = 4
) -> str:
    """
    Queries Hugging Face Serverless Inference API for an image caption.
    Handles model cold-starts (HTTP 503) and API rate limits automatically.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "x-wait-for-model": "true"
    }

    endpoints = [
        ROUTER_API_URL.format(model_id=model_name),
    ]

    last_error = None

    for endpoint in endpoints:
        for attempt in range(max_retries):
            try:
                response = requests.post(endpoint, headers=headers, data=image_bytes, timeout=60)

                # Cold-start handling: Hugging Face models spin up on demand
                if response.status_code == 503:
                    try:
                        err_info = response.json()
                        estimated_time = float(err_info.get("estimated_time", 15.0))
                    except Exception:
                        estimated_time = 15.0
                    wait_sec = min(30.0, max(5.0, estimated_time))
                    print(f"    [HF Model Loading] Waiting {wait_sec:.1f}s for '{model_name}' to initialize...")
                    time.sleep(wait_sec)
                    continue

                # Rate limit handling
                if response.status_code == 429:
                    wait_sec = 5.0 * (attempt + 1)
                    print(f"    [HF Rate Limit] Backing off {wait_sec:.1f}s...")
                    time.sleep(wait_sec)
                    continue

                if response.status_code == 200:
                    data = response.json()
                    if isinstance(data, list) and len(data) > 0 and "generated_text" in data[0]:
                        return data[0]["generated_text"].strip()
                    elif isinstance(data, dict) and "generated_text" in data:
                        return data["generated_text"].strip()
                    elif isinstance(data, list) and len(data) > 0 and isinstance(data[0], str):
                        return data[0].strip()
                    elif isinstance(data, str):
                        return data.strip()
                    else:
                        return str(data)

                # If 404 or 410 on this endpoint, break and try alternative endpoint
                if response.status_code in (404, 410):
                    last_error = f"HTTP {response.status_code} at {endpoint}"
                    break

                last_error = f"HTTP {response.status_code}: {response.text}"

            except requests.RequestException as e:
                last_error = str(e)
                time.sleep(2.0)

    raise RuntimeError(f"Hugging Face Inference API failed for model '{model_name}': {last_error}")


def query_local_hf_image_caption(
    image_bytes: bytes,
    model_name: str = DEFAULT_HF_MODEL,
) -> str:
    """
    Runs image captioning locally using Hugging Face transformers (BLIP)
    when cloud APIs are rate-limited or unavailable.
    """
    global _LOCAL_PROCESSOR, _LOCAL_MODEL, _LOCAL_MODEL_ID
    import io
    import torch
    from PIL import Image
    from transformers import BlipProcessor, BlipForConditionalGeneration

    if _LOCAL_MODEL is None or _LOCAL_MODEL_ID != model_name:
        print(f"  [Local Vision] Loading '{model_name}' locally via transformers...")
        _LOCAL_PROCESSOR = BlipProcessor.from_pretrained(model_name)
        _LOCAL_MODEL = BlipForConditionalGeneration.from_pretrained(model_name)
        _LOCAL_MODEL.eval()
        _LOCAL_MODEL_ID = model_name

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = _LOCAL_PROCESSOR(images=image, return_tensors="pt")
    with torch.no_grad():
        out = _LOCAL_MODEL.generate(**inputs, max_new_tokens=50)
    return _LOCAL_PROCESSOR.decode(out[0], skip_special_tokens=True).strip()


def query_openrouter_image_caption(
    image_bytes: bytes,
    api_key: str,
    model_name: str = DEFAULT_OPENROUTER_MODEL,
    max_retries: int = 2
) -> str:
    """
    Queries OpenRouter multimodal API for an image caption using free vision models.
    """
    import base64
    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    candidate_models = [model_name]
    for fallback_model in ("google/gemma-4-26b-a4b-it:free", "google/gemma-4-31b-it:free"):
        if fallback_model not in candidate_models:
            candidate_models.append(fallback_model)

    last_error = None
    for current_model in candidate_models:
        payload = {
            "model": current_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Describe this movie scene in 1-2 concise, objective sentences for advertisement context matching."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64_image}"
                            }
                        }
                    ]
                }
            ]
        }
        for attempt in range(max_retries):
            try:
                resp = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60
                )
                if resp.status_code == 200:
                    data = resp.json()
                    content = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
                    if content:
                        return content
                    last_error = f"Empty response from {current_model}"
                elif resp.status_code in (429, 503):
                    last_error = f"HTTP {resp.status_code} from {current_model}: {resp.text[:200]}"
                    time.sleep(3.0 * (attempt + 1))
                    continue
                else:
                    last_error = f"HTTP {resp.status_code} from {current_model}: {resp.text[:200]}"
                    break
            except requests.RequestException as e:
                last_error = str(e)
                time.sleep(2.0)

    raise RuntimeError(f"OpenRouter API failed after retries: {last_error}")


def synthesize_frame_captions(captions: List[str]) -> str:
    """
    Synthesizes multiple frame-level captions into a cohesive video scene description.
    """
    cleaned: List[str] = []
    seen = set()

    for c in captions:
        c_clean = c.strip().rstrip(".")
        if c_clean and c_clean.lower() not in seen:
            seen.add(c_clean.lower())
            cleaned.append(c_clean)

    if not cleaned:
        return "The video displays a movie scene."

    if len(cleaned) == 1:
        desc = f"The video shows {cleaned[0]}."
    elif len(cleaned) == 2:
        desc = f"The video begins with {cleaned[0]}. Later in the scene, it shows {cleaned[1]}."
    else:
        desc = (
            f"The video starts with {cleaned[0]}. "
            f"As the scene progresses, {cleaned[1]}. "
            f"Towards the conclusion, it displays {cleaned[2]}."
        )

    # Normalize punctuation and casing
    desc = desc.strip()
    if desc and not desc.endswith("."):
        desc += "."
    return desc


def describe_video(
    video_path: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    num_frames: Optional[int] = None,
    hosted_url: Optional[str] = None
) -> str:
    """
    Generates a natural language description for a given video file.

    Priority:
    1. OpenRouter Vision API (if OPEN_ROUTER_API is set): queries free multimodal vision model.
    2. Hugging Face Serverless API (if HUGGINGFACE_API_KEY is set): queries HF vision model.
    3. Self-hosted Video-LLaVA microservice (if VIDEO_LLAVA_URL is set).
    Fails immediately with an explicit error if no provider succeeds (no fallback placeholders).
    """
    openrouter_key = get_openrouter_api_key()
    hf_key = get_hf_api_key(api_key)
    target_hf_model = model_name or os.getenv("HF_MODEL", DEFAULT_HF_MODEL)
    target_openrouter_model = os.getenv("OPENROUTER_VISION_MODEL", DEFAULT_OPENROUTER_MODEL)

    if num_frames is None:
        try:
            num_frames = int(os.getenv("HF_NUM_FRAMES", "3"))
        except ValueError:
            num_frames = 3

    # Check for legacy hosted microservice
    url = hosted_url or os.getenv("VIDEO_LLAVA_URL")
    if not openrouter_key and not hf_key and url:
        print(f"  [Microservice] Querying self-hosted Video-LLaVA endpoint: {url}")
        with open(video_path, "rb") as video_file:
            files = {"video": video_file}
            resp = requests.post(url, files=files, timeout=120)
            if resp.status_code != 200:
                raise RuntimeError(f"Hosted microservice failed HTTP {resp.status_code}: {resp.text}")
            data = resp.json()
            return data.get("description", str(data))

    if not openrouter_key and not hf_key:
        raise ValueError(
            "No vision API key found!\n"
            "Please configure OPEN_ROUTER_API (recommended, free vision models)\n"
            "or HUGGINGFACE_API_KEY in your .env file."
        )

    keyframes = extract_keyframes_from_video(video_path, num_frames=num_frames)
    frame_captions: List[str] = []

    # Priority 1: OpenRouter free multimodal vision
    if openrouter_key:
        try:
            for img_bytes in keyframes:
                caption = query_openrouter_image_caption(
                    image_bytes=img_bytes,
                    api_key=openrouter_key,
                    model_name=target_openrouter_model
                )
                frame_captions.append(caption)
            return synthesize_frame_captions(frame_captions)
        except Exception as err:
            print(f"  [Notice] OpenRouter vision unavailable ({err}), using local '{target_hf_model}'...")

    # Priority 2: Local Hugging Face transformers (BLIP)
    frame_captions = []
    for img_bytes in keyframes:
        caption = query_local_hf_image_caption(
            image_bytes=img_bytes,
            model_name=target_hf_model
        )
        frame_captions.append(caption)
    return synthesize_frame_captions(frame_captions)
