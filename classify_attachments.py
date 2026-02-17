import os
import json
import re
import base64
from pathlib import Path
from typing import Dict, List

from mailparser import parse_from_file
from dotenv import load_dotenv
from helpers import call_ai_api, AttachmentClassification, build_comment_messages, build_text_messages

# Load environment variables from .env file
load_dotenv()


COMMENTS_CACHE_PATH = Path("comments_cache.json")


def extract_html_body_and_attachments(eml_path: str):
    mail = parse_from_file(eml_path)
    html_body = mail.text_html
    if isinstance(html_body, list):
        html_body = "\n".join(html_body)
    html_body = html_body or ""
    attachments = [att.get("filename") for att in mail.attachments if att.get("filename") and re.match(r"example_\d+_attachment_\d+\.", att.get("filename"))]
    return html_body, sorted(set(attachments)), mail


def load_comments_cache(path: Path) -> dict:
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_comments_cache(path: Path, cache: dict):
    with open(path, "w") as f:
        json.dump(cache, f, indent=2)


def summarize_attachment(filename: str, payload: bytes, provider: str) -> str:
    prompt = "Summarize this attachment content in one short comment. OCR the contents if image, or summarize with the text content if text-based, or describe the image if image-based. if its PDF then only mention if its important if its transaction\bill\receipt and mention in english what it is."
    messages = build_comment_messages(filename, payload, provider, prompt)
    resp = call_ai_api(provider, messages)
    return (resp.content if hasattr(resp, "content") else resp).strip() or "no readable text"


def build_comments(attachment_filenames: List[str], mail, cache: dict, provider: str, source_path: str) -> Dict[str, str]:
    att_map = {att.get("filename"): att for att in mail.attachments}
    comments = {}
    for name in attachment_filenames:
        cached = cache.get(name, "")
        if cached and cached.strip():
            comments[name] = cached
            print(f"  {source_path}::{name} > Comment  (cached): {cached}")
            continue
        payload = att_map.get(name, {}).get("payload") or b""
        if isinstance(payload, str):
            try:
                payload = base64.b64decode(payload)
            except Exception:
                payload = payload.encode()
        comment = summarize_attachment(name, payload if isinstance(payload, (bytes, bytearray)) else b"", provider).strip()
        comment = comment or "no readable text"
        cache[name] = comment
        comments[name] = comment
        print(f"  {source_path}::{name} > Comment: {comment}")
    return comments


def clean_html_for_analysis(html: str) -> str:
    if not html:
        return ""

    # Decode HTML entities if needed
    import html as html_lib

    try:
        html = html_lib.unescape(html)
    except:
        pass

    # Use Beautiful Soup to remove style tags, style attributes, class attributes, and comments
    from bs4 import BeautifulSoup, Comment

    try:
        soup = BeautifulSoup(html, "html.parser")

        # Remove all <style> tags and their content
        for style_tag in soup.find_all("style"):
            style_tag.decompose()

        # Remove HTML comments
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()

        # Remove style and class attributes from all elements
        for element in soup.find_all(True):
            if element.has_attr("style"):
                del element["style"]
            if element.has_attr("class"):
                del element["class"]

        # Convert back to string with pretty printing
        html = soup.prettify()
    except Exception as e:
        print(f"Warning: Beautiful Soup processing failed: {e}")

    return html.strip()


# Prompt template for classifying attachments
CLASSIFICATION_PROMPT_TEMPLATE = """You are analyzing an email to classify its attachments as "relevant" (meaningful content to extract) or "irrelevant" (noise/decorative).

## Classification Criteria

**Relevant** - Attachments containing actual information, documents, or content the recipient should review:
- Scanned documents (invoices, receipts, contracts, statements, medical records, etc.)
- PDFs with transaction/billing/information content
- Reports, spreadsheets, presentations, or data files
- Any image that appears to be a document screenshot or scan
- Attachments explicitly mentioned or referenced in email body as something to review
- Document-like content even if OCR shows "dummy text" (scanned docs often have poor OCR)

**Irrelevant** - Purely visual/decorative elements with no informational value:
- Company logos and branding images
- Social media icons (Facebook, Twitter, LinkedIn, etc.)
- Email signature elements
- Decorative dividers, spacers, or background patterns
- Stock marketing imagery
- Generic header/footer images

## Key Decision Framework

1. **Scanned Documents Rule**: If the comment suggests the attachment is a scanned document, receipt, invoice, or statement—even with poor/dummy OCR—**MARK AS RELEVANT**. Scanned documents are critical business records.

2. **HTML Context Rule**: Check how the attachment appears in HTML:
   - Embedded in flow with descriptive text → likely relevant
   - In signature/footer area → likely irrelevant
   - Listed as "attached document" or similar → relevant
   - Used as icon/button with no reference → likely irrelevant

3. **Comment as Context**: The attachment comment summarizes actual content. If comment describes document/transaction/receipt content OR mentions "scanned document", "invoice", "receipt", "statement", etc. → **RELEVANT**. This includes placeholder/watermark images containing such text—they're part of the document pipeline and should be preserved. Only ignore if comment clearly describes purely decorative element (logo, icon, signature image) without any document-related terminology.

4. **Default to Relevant when uncertain**: When an attachment's purpose is ambiguous, default to **relevant**. It's safer to preserve potentially important content than discard it.

Attachments to classify (JSON array with filename + content summary from comment):
{attachments_json}

HTML Body:
{html_body}

Respond with JSON:
{{
  "relevant": ["filename1", "filename2", ...],
  "irrelevant": ["filename3", "filename4", ...]
}}

Every attachment must be in exactly one category. Return only JSON, no explanation."""


def classify_attachments(
    html_body: str, attachment_filenames: List[str], attachment_comments: Dict[str, str], provider: str
) -> Dict[str, List[str]]:
    if not attachment_filenames:
        return {"relevant": [], "irrelevant": []}
    cleaned_html = clean_html_for_analysis(html_body)
    max_html_length = 200000
    if len(cleaned_html) > max_html_length:
        cleaned_html = cleaned_html[:max_html_length] + "... [truncated]"
    prompt = CLASSIFICATION_PROMPT_TEMPLATE.format(
        attachments_json=json.dumps(
            [{"filename": f, "comment": attachment_comments.get(f, "")} for f in attachment_filenames],
            indent=2,
        ),
        html_body=cleaned_html,
    )
    messages = build_text_messages(prompt, provider)
    result = call_ai_api(provider, messages, AttachmentClassification)
    result = result.model_dump()
    relevant_set = {a for a in result.get("relevant", []) if a in attachment_filenames}
    irrelevant = [a for a in result.get("irrelevant", []) if a in attachment_filenames and a not in relevant_set]
    missing = set(attachment_filenames) - relevant_set - set(irrelevant)
    irrelevant += list(missing)
    return {"relevant": sorted(relevant_set), "irrelevant": sorted(irrelevant)}


def extract_and_save_attachments(mail, attachment_filenames: List[str], example_num: str, debug_dir: Path) -> Dict[str, str]:
    """
    Extract and save actual attachment files from email message.

    Args:
        mail: Parsed mailparser object
        attachment_filenames: List of attachment filenames to extract
        example_num: Example number for folder organization
        debug_dir: Base debug directory path

    Returns:
        Dictionary mapping filenames to their saved paths
    """
    attachments_dir = debug_dir / "attachments" / example_num
    attachments_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = {}

    for att in mail.attachments:
        filename = att.get("filename")
        if filename in attachment_filenames:
            payload = att.get("payload")
            if isinstance(payload, str):
                payload = base64.b64decode(payload)
            if payload:
                save_path = attachments_dir / filename
                with open(save_path, "wb") as f:
                    f.write(payload)
                saved_paths[filename] = str(save_path)

    return saved_paths


def save_debug_data(
    example_num: str, eml_file: Path, mail, html_body: str, attachment_filenames: List[str], classification: Dict, comments: Dict[str, str], debug_dir: Path
):
    """
    Save debug data for an email including .eml copy, HTML, metadata, and attachments.

    Args:
        example_num: Example number from filename
        eml_file: Path to original .eml file
        mail: Parsed mailparser object
        html_body: Extracted HTML body
        attachment_filenames: List of attachment filenames
        classification: Classification result dict
        comments: Attachment comments map
        debug_dir: Base debug directory path
    """
    try:
        # Copy .eml file
        emails_dir = debug_dir / "emails"
        emails_dir.mkdir(exist_ok=True)
        import shutil

        shutil.copy2(eml_file, emails_dir / eml_file.name)
    except Exception as e:
        print(f"  Warning: Could not copy .eml file to debug: {e}")

    try:
        # Save cleaned HTML body (reflects what's actually sent to LLM)
        html_dir = debug_dir / "html"
        html_dir.mkdir(exist_ok=True)
        cleaned_html = clean_html_for_analysis(html_body)
        with open(html_dir / f"{example_num}.html", "w", encoding="utf-8") as f:
            f.write(str(cleaned_html))
    except Exception as e:
        print(f"  Warning: Could not save HTML to debug: {e}")

    try:
        # Save metadata
        metadata_dir = debug_dir / "metadata"
        metadata_dir.mkdir(exist_ok=True)
        metadata = {
            "example_num": example_num,
            "html_body_length": len(html_body),
            "attachments": attachment_filenames,
            "classification": classification,
            "comments": comments,
        }
        with open(metadata_dir / f"{example_num}_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
    except Exception as e:
        print(f"  Warning: Could not save metadata to debug: {e}")

    try:
        # Extract and save attachments
        saved_attachments = extract_and_save_attachments(mail, attachment_filenames, example_num, debug_dir)
        if saved_attachments:
            print(f"  Debug: Saved {len(saved_attachments)} attachment files")
    except Exception as e:
        print(f"  Warning: Could not extract attachments to debug: {e}")


def main():
    provider = os.getenv("AI_PROVIDER", "anthropic")
    comments_cache = load_comments_cache(COMMENTS_CACHE_PATH)

    # Setup paths
    examples_dir = Path("examples")
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    debug_dir = Path("debug")
    debug_dir.mkdir(exist_ok=True)

    # Process all .eml files
    eml_files = sorted(examples_dir.glob("*.eml"))

    if not eml_files:
        print(f"No .eml files found in {examples_dir}")
        return

    print(f"Found {len(eml_files)} .eml files to process")

    for eml_file in eml_files:
        print(f"\nProcessing {eml_file.name}...")

        try:
            # Extract HTML body and attachments
            html_body, attachments, mail = extract_html_body_and_attachments(str(eml_file))

            if not html_body:
                print(f"  Warning: No HTML body found in {eml_file.name}")

            if not attachments:
                print(f"  Warning: No attachments found in {eml_file.name}")
                # Create empty output
                result = {"relevant": [], "irrelevant": [], "comments": {}}
            else:
                print(f"  Found {len(attachments)} attachments: {', '.join(attachments)}")
                comments = build_comments(attachments, mail, comments_cache, provider, str(eml_file))
                save_comments_cache(COMMENTS_CACHE_PATH, comments_cache)

                # Classify attachments
                result = classify_attachments(html_body, attachments, comments, provider)
                result["comments"] = {f: comments.get(f, "") for f in attachments}

            # Generate output filename
            match = re.search(r"example_(\d+)", eml_file.name)
            if match:
                example_num = match.group(1)
                output_file = output_dir / f"attachments_{example_num}.json"

                # Write output
                with open(output_file, "w") as f:
                    json.dump(result, f, indent=2)

                print(f"  ✓ Saved to {output_file}")
                print(f"    Relevant: {len(result['relevant'])}, Irrelevant: {len(result['irrelevant'])}")

                # Save debug data
                save_debug_data(example_num, eml_file, mail, html_body, attachments, result, result.get("comments", {}), debug_dir)
            else:
                print(f"  Error: Could not extract example number from {eml_file.name}")

        except Exception as e:
            print(f"  Error processing {eml_file.name}: {e}")
            import traceback

            traceback.print_exc()

    print(f"\n✓ Processing complete!")


if __name__ == "__main__":
    main()
