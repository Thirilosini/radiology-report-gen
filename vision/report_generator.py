import io
import os
from google import genai
from google.genai import types
from PIL import Image


SYSTEM_INSTRUCTION = """You are a clinical radiology documentation assistant drafting preliminary notes for review.
Rules:
1. Only describe what is visible in the scan image and mentioned in the clinical note. Do not guess or invent facts.
2. Mention limits such as a single 2D slice/image or missing clinical details.
3. Always state that a qualified clinician must review and verify the draft.
4. Use these headings:
   - Technique & Modality
   - Clinical Indication
   - Findings
   - Impression
   - Disclaimer & Limitations
"""


def _to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def generate_radiology_report(
    image: Image.Image,
    metadata: dict,
    clinical_history: str = "",
    model_name: str = "gemini-3.5-flash-lite",
) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)
    png_bytes = _to_png_bytes(image)

    prompt = f"""Draft a preliminary radiology report.
Metadata: {metadata}
Clinical History: {clinical_history.strip() or "Not provided"}
"""

    response = client.models.generate_content(
        model=model_name,
        contents=[
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )
    return response.text or "No report generated."