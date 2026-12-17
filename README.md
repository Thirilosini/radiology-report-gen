# Radiologist Report Generator

An AI-assisted medical imaging drafting workspace built with **Streamlit**, **PyTorch (ResNet18 + Grad-CAM)**, and **Google Gemini** (`google-genai`). Users can upload medical scans (`.dcm`, `.png`, `.jpg`, `.jpeg`), inspect scan metadata and spatial attention overlays, draft structured radiology reports with clinician review in mind, log cases in SQLite, and export reports as Markdown or PDF.

> **Educational & Drafting Disclaimer:** This application is intended strictly for educational exploration, software engineering demonstration, and preliminary report drafting support. It is **not** a cleared or validated medical device and must not be used for standalone diagnosis. Every AI-generated draft and model score must be reviewed and verified by a qualified clinician before any clinical use.

---

## Key Features

- **Scan & DICOM Ingestion (`ingestion/scan_loader.py`):** Loads `.dcm`, `.png`, `.jpg`, and `.jpeg` scans, supports multi-slice navigation, and displays scan metadata.
- **Vision & Explainability (`models/classifier_gradcam.py`):** Runs a PyTorch ResNet18 classifier and generates Grad-CAM spatial activation overlays to highlight regions of focus.
- **Structured Draft Reporting (`vision/report_generator.py` & `vision/report_validator.py`):** Uses Gemini to draft structured sections (Technique/View, Clinical Indication, Observations, Preliminary Impression) that can be edited directly in the UI alongside basic consistency checks.
- **Case History Log (`storage/history_store.py`):** Persists logged cases in a local SQLite database (`cases_history.db`) for browsing in the **History** tab.
- **Markdown & PDF Export (`export/report_exporter.py`):** Exports reviewed drafts as downloadable `.md` and `.pdf` files.
- **Multi-View Navigation & Dark Clinical UI (`app.py`):** Includes **Home**, **About**, **How It Works**, and **Disclaimer** views in a 3-column workspace.

---

## Project Structure

```text
radiology_report_gen/
├── app.py
├── ingestion/
│   └── scan_loader.py
├── models/
│   └── classifier_gradcam.py
├── vision/
│   ├── report_generator.py
│   └── report_validator.py
├── storage/
│   └── history_store.py
├── export/
│   └── report_exporter.py
├── .streamlit/
│   └── config.toml
├── requirements.txt
└── README.md
