import base64
from pathlib import Path
from typing import List

import instructor
import anthropic
from openai import OpenAI
from pydantic import BaseModel

class AttachmentClassification(BaseModel):
    relevant: List[str]
    irrelevant: List[str]

class StringResponse(BaseModel):
    content: str

def build_text_messages(text: str, provider: str) -> List[dict]:
    if provider == "anthropic":
        return [{"role": "user", "content": [{"type": "text", "text": text}]}]
    return [{"role": "user", "content": text}]


def build_comment_messages(filename: str, payload: bytes, provider: str, prompt: str) -> List[dict]:
    ext = Path(filename).suffix.lower()
    if not payload:
        return build_text_messages(prompt, provider)

    b64 = base64.b64encode(payload).decode("utf-8")
    if ext == ".pdf":
        mime = "application/pdf"
    elif ext in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
        mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else f"image/{ext.lstrip('.')}"
    else:
        text = payload.decode("utf-8", errors="ignore")
        return build_text_messages(f"{prompt}\n\n{text[:8000]}", provider)

    if provider == "anthropic":
        if ext == ".pdf":
            content = [
                {
                    "type": "document",
                    "source": {"type": "base64", "media_type": mime, "data": b64},
                },
                {"type": "text", "text": prompt},
            ]
            return [{"role": "user", "content": content}]
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
            {"type": "text", "text": prompt},
        ]
        return [{"role": "user", "content": content}]

    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "url": f"data:{mime};base64,{b64}"},
    ]
    return [{"role": "user", "content": content}]

def call_ai_api(provider="anthropic", messages=None, response_model=None):
    messages = messages or []
    response_model = response_model or StringResponse
    if provider == "anthropic":
        client = instructor.from_anthropic(anthropic.Anthropic(), mode=instructor.Mode.ANTHROPIC_JSON)
        return client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=4096,
            messages=messages,
            response_model=response_model,
        )
    client = instructor.from_openai(OpenAI())
    return client.chat.completions.create(model="gpt-5-mini", messages=messages, response_model=response_model)
