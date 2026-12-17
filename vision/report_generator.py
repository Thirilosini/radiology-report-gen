import io
import os
from google import genai
from google.genai import types
from PIL import Image

SYSTEM_INSTRUCTION = """You are a clinical radiology drafting assistant supporting educational and clinician-reviewed workflows.
Write clear, concise, objective draft radiology report text based strictly on the provided scan image, metadata, optional clinical indication, and auxiliary classifier summary.
Do not invent findings not visible or supported by the provided inputs.
Use clear sections:
- Technique / View
- Clinical Indication
- Observations
- Preliminary Impression (Draft for Clinician Review)
Include a brief reminder that this is a preliminary draft requiring qualified clinician verification."""


def generate_radiology_report(
    image: Image.Image,
    metadata: dict,
    clinical_history: str = "",
    ml_summary: dict | None = None,
) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    history_text = clinical_history.strip() if clinical_history and clinical_history.strip() else "Not provided"
    ml_text = (
        f"Top label: {ml_summary.get('top_label')} (confidence: {ml_summary.get('top_confidence')}); "
        f"All scores: {ml_summary.get('probabilities')}; "
        f"Custom weights loaded: {ml_summary.get('using_custom_weights')}"
        if ml_summary
        else "Not run"
    )

    prompt = (
        f"Scan Metadata: {metadata}\n"
        f"Clinical History / Indication: {history_text}\n"
        f"Auxiliary Classifier Output: {ml_text}\n\n"
        "Draft a structured preliminary radiology report for clinician review."
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
        ),
    )

    return response.text or "No report text returned."
