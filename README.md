# Radiologist Report Generator (X-Ray, CT & MRI)

A Streamlit web application that assists in generating preliminary, structured draft radiology reports from uploaded medical scans using Google Gemini (`google-genai`).

> **Disclaimer:** This tool is a preliminary drafting aid built for educational and clinician-reviewed use only. It does **not** provide a standalone medical diagnosis and should not replace evaluation by a qualified radiologist or physician.

## Features

- **Multi-format Scan Upload:** Supports `.dcm` (DICOM), `.png`, `.jpg`, and `.jpeg` files.
- **Scan Preview & Metadata:** Displays the uploaded scan alongside extracted metadata (`filename`, `modality`, `slices`, `width`, `height`).
- **Clinical Context Input:** Optional sidebar field to add clinical history or indication (e.g., *Persistent cough, rule out consolidation*).
- **AI-Generated Draft Reports:** Uses the Gemini API to generate structured draft reports tailored to the uploaded image and clinical notes.
- **Review, Edit & Export:** Edit the generated draft directly in the browser and download it as a Markdown (`.md`) file.

## Tech Stack

- **Frontend / App Framework:** [Streamlit](https://streamlit.io/)
- **AI Model SDK:** [Google GenAI (`google-genai`)](https://pypi.org/project/google-genai/)
- **Image & DICOM Processing:** `pydicom`, `Pillow`, `NumPy`

## Project Structure

```text
radiology_report_gen/
├── app.py                      # Main Streamlit UI and session logic
├── ingestion/
│   └── scan_loader.py          # DICOM and image loading + metadata extraction
├── vision/
│   └── report_generator.py     # Gemini API integration and prompt handling
├── requirements.txt            # Python dependencies
└── .gitignore                  # Excludes .venv, cache, and local secrets
