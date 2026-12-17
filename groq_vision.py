import base64
import io
import re
import config
from openai import OpenAI
from PIL import Image

GROQ_URL = "https://api.groq.com/openai/v1"
VISION_MODEL = getattr(config, "VISION_MODEL", "qwen/qwen3.8-27b") 
SAFETY_MODEL = "openai/gpt-oss-safeguard-20b"                

BLOCKED = ["kill", "weapon", "gun", "bomb", "drugs", "suicide", "self-harm", "nude", "naked", "gore"]
BLOCKED_PATTERN = r"\b(" + "|".join(BLOCKED) + r")"  

TUTOR = (
    "You are a friendly tutor for students aged 8 to 16. Look at the picture and answer the question "
    "simply, step by step. If the picture or question is not suitable for children, say you cannot help with it."
)


def get_client():
    key = getattr(config, "GROQ_API_KEY", "")
    if not key or key == "YOUR_GROQ_API_KEY":
        return None
    return OpenAI(api_key=key, base_url=GROQ_URL)


def is_safe(question):
    """Layer 1: a quick word list. Layer 2: Groq's safety model. Returns (ok, reason)."""
    if re.search(BLOCKED_PATTERN, question.lower()):
        return False, "it uses a blocked word"
    client = get_client()
    if client is None:
        return True, "word list only (no key yet)"
    try:
        r = client.chat.completions.create(
            model=SAFETY_MODEL,
            max_tokens=400,
            reasoning_effort="low",
            messages=[
                {"role": "system", "content": "You check questions from children in a learning app. "
                                              "Reply SAFE or UNSAFE, then a short reason."},
                {"role": "user", "content": question},
            ],
        )
        verdict = (r.choices[0].message.content or "").strip()
        if verdict.upper().startswith("SAFE"):
            return True, "safe"
        return False, "the safety model did not mark it SAFE"  
    except Exception:
        return True, "word list only (safety model busy)"


def shrink(image_bytes, max_side=1024):
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()

def explain_image(images_bytes, question, tutor=TUTOR, max_tokens=700):
    """Returns (answer, error)."""
    client = get_client()
    if client is None:
        return None, "⚠️ Please set your Groq API key in config.py first."
    try:
        photo = shrink(images_bytes)
    except Exception :
        return None, "⚠️ Could not process the photo. Please try a different one."
    try:
        r = client.chat.completions.create(
            model=VISION_MODEL,
            max_tokens= max_tokens,
            temperature=0.3,
            messages=[
                {"role": "system", "content": tutor},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Question: {question}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{photo}"}},
                ]},
            ],
        )
        answer = r.choices[0].message.content
        if answer and answer.strip():
            return answer, None
        return None, "⚠️ The AI did not return an answer. Please try again."
    except Exception as e:
        if "429" in str(e):
            return None, "⚠️ Unauthorized. Please check your Groq API key in config.py."
        return None, f" error while reading the photo: {type(e).__name__}: {str(e) [:200]}"