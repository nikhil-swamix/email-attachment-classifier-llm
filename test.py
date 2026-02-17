import base64
import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from mailparser import parse_from_file
from openai import OpenAI


def build_content(filename: str, payload: bytes) -> list:
    prompt = "read describe whats in this in 2 lines max."
    ext = Path(filename).suffix.lower()
    logger.info("Building content for file={} ext={}", filename, ext)
    content = [{"type": "input_text", "text": prompt}]
    if not payload:
        logger.warning("Empty payload for {}", filename)
        return content

    b64 = base64.b64encode(payload).decode("utf-8")
    if ext == ".pdf":
        logger.info("Using input_file for PDF, bytes={} b64_len={}", len(payload), len(b64))
        return [
            {"type": "input_file", "filename": filename, "file_data": f"data:application/pdf;base64,{b64}"},
            {"type": "input_text", "text": prompt},
        ]
    if ext in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
        mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else f"image/{ext.lstrip('.')}"
        logger.info("Using input_image mime={} bytes={} b64_len={}", mime, len(payload), len(b64))
        return content + [{"type": "input_image", "image_url": f"data:{mime};base64,{b64}"}]

    text = payload.decode("utf-8", errors="ignore")
    logger.info("Using text fallback, decoded_len={}", len(text))
    return [{"type": "input_text", "text": f"{prompt}\n\n{text[:8000]}"}]


def main():
    load_dotenv()
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        logger.error("OPENAI_API_KEY is not set")
        raise SystemExit(1)

    if api_key != os.getenv("OPENAI_API_KEY"):
        logger.warning("OPENAI_API_KEY had trailing whitespace; trimmed")

    model = os.getenv("OPENAI_MODEL", "gpt-5-mini")
    eml_path = Path("examples/example_00001.eml")
    logger.info("Reading eml={}", eml_path)
    if not eml_path.exists():
        logger.error("EML file not found: {}", eml_path)
        raise SystemExit(1)

    mail = parse_from_file(str(eml_path))
    logger.info("Parsed mail: attachments={}", len(mail.attachments))
    if not mail.attachments:
        logger.error("No attachments found")
        raise SystemExit(1)

    att = mail.attachments[0]

    filename = att.get("filename") or "unknown"
    payload = att.get("payload") or b""
    logger.info("Selected attachment: {}", filename)
    logger.info("Payload type={} len={}", type(payload), len(payload) if hasattr(payload, "__len__") else None)

    if isinstance(payload, str):
        try:
            payload = base64.b64decode(payload)
            logger.info("Decoded base64 payload, bytes={}", len(payload))
        except Exception as exc:
            raise SystemExit(f"Failed to decode base64 payload: {exc}") from exc
    content = build_content(filename, payload if isinstance(payload, (bytes, bytearray)) else b"")
    logger.info("Built content blocks: {}", [c.get("type") for c in content])

    client = OpenAI(api_key=api_key)
    logger.info("Calling model={}", model)
    resp = client.responses.create(
        model=model,
        input=[{"role": "user", "content": content}],
        # max_output_tokens=800,
    )

    logger.info("Response output_text: {}", resp.output_text)
    logger.info("Response output raw: {}", resp.output)


if __name__ == "__main__":
    main()
