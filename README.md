# Swara Lens

> **Optical Music Recognition and Western Score Translation for Sinhala Swara Notation.**  
> Built for **DevFest AI Kasthiram Hackathon — Track 3: Heritage & Local Knowledge**.
>
> **Note (Hackathon POC):** This project is a quick proof-of-concept (POC) developed under hackathon time constraints. Many implementation choices and engineering practices here reflect rapid prototyping and will be further refined and improved in future iterations.

---

## Demo Video

[![Swara Lens Demo Video](https://img.youtube.com/vi/-4rn2NSBkDo/maxresdefault.jpg)](https://youtu.be/-4rn2NSBkDo)

Watch the demo on YouTube: [https://youtu.be/-4rn2NSBkDo](https://youtu.be/-4rn2NSBkDo)

---

## 1. Problem and Objective

Across Sri Lanka and South Asia, thousands of traditional songs, classical *ragas*, and *Sarala Gee* (සරල ගී) pieces exist exclusively as printed or handwritten swara notation (*භාත්ඛණ්ඩේ ස්වර ප්‍රස්තාර*). Because this notation exists solely as physical documents or raster images:
- It cannot be indexed, searched, or digitally preserved.
- Musicians trained in Western notation cannot read or perform it without manual, note-by-note transliteration.
- Transcribing complex compositions by hand takes hours per sheet and is prone to human error.

**Swara Lens** provides an automated visual translation pipeline converting images of Sinhala swara notation into:
1. **High-Resolution Western Notation Sheet Images (PNG)**: Publication-ready scores showing Western pitch names (English letters), original swaras, and lyrics.
2. **Standard Music Formats**:
   - **Western Lead Sheet (TXT)**: Melody notes aligned over lyric text.
   - **Aligned Score (TXT)**: Side-by-side measure grid with Western and Sinhala swaras.
   - **ABC Notation (.abc)**: Standard plain-text notation directly importable into MuseScore, Sibelius, or LilyPond.
   - **Structured Tabular Data (CSV)**: Note-by-note pitch, duration, and confidence values.
3. **Dynamic Transposition**: Immediate re-calculation of Western notes across all 12 musical keys (`Sa = C, D, Eb, G...`).
4. **Interactive Verification Table**: Human-in-the-loop review interface for musicians.
5. **Bilingual Musicological Commentary**: Academic analysis in Sinhala and English for Track 3 evaluation.
6. **Audio Preview**: Approximate synthesizer preview for pitch auditioning.

---

## 2. Architecture and Pipeline

```mermaid
flowchart TD
    A["Notation Document (Photo / Scan)"] --> B["Pass 1: Layout Detection (Gemini 2.5 Flash)"]
    B --> C["Header: Title, Raga, Taal, BPM"]
    B --> D["Line Bounding Boxes (ymin, xmin, ymax, xmax)"]
    D --> E["Line Cropping (Pillow)"]
    E --> F["Pass 2: Line Transcription (Gemini 2.5 Flash)"]
    F --> G["Pass 3: Deterministic Rule Validator (Code)"]
    G --> H{"Measure Beat Count and Symbols Valid?"}
    H -->|Fail| I["Pass 4: Targeted Repair Agent (Gemini)"]
    I --> J{"Repair Succeeded? (Max 2 retries)"}
    J -->|Yes| G
    J -->|No| K["Flag Low Confidence for Musician Review"]
    H -->|Pass| L["Pass 5: Western Pitch Mapper (Code)"]
    K --> L
    L --> M["Primary Output: Graphic Score and Multi-Format Transcripts"]
    M --> N["PNG Sheet Image Export"]
    M --> O["Lead Sheet, ABC Notation, CSV Export"]
    L --> P["Secondary Output: Approximate Audio Preview"]
```

---

## 3. Technology Stack

- **Environment & Package Management**: `uv`
- **LLM / Vision**: Google Gemini models (`gemini-2.5-flash` via the Google GenAI SDK `google-genai`).
- **AI Development Assistant**: Google Antigravity.
- **Graphic Sheet Rendering**: `Pillow` with `NotoSansSinhala` and `DejaVuSans` typography.
- **Rule Verification & Schemas**: `pydantic` runtime validation and `PyYAML` musicological rules.
- **Music Formats**: ABC notation generator, standard CSV, aligned text, and `mido` / `scipy` audio preview.
- **Web Interface**: `Streamlit` with clean, minimalist design and zero emoji clutter.
- **Evaluation**: `rapidfuzz` (Levenshtein Symbol Error Rate), `pandas`, `tabulate`, `pytest`.

---

## 5. Quickstart

### Installation
```bash
# Clone the repository
git clone <repo-url>
cd DevFestHackathonProject

# Install dependencies using uv
uv sync
```

### Configuration
Configure your Google AI Studio API key in `.env`:
```ini
GEMINI_API_KEYS=your_key_1,your_key_2
```
Multiple keys are automatically pooled with zero-downtime fallback on quota exhaustion.

### Launch the Application
```bash
uv run streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser:
- Load any document from the dataset archive or upload an image.
- Click **Transcribe Notation** to generate the Western lead sheet, graphic score image, and ABC notation.

### Run Unit Tests
```bash
uv run pytest
```

### CLI Batch Processing
```bash
uv run swaralens data/dev/hanthanata_payana_sanda.png --tonic C --config C
```

---

## 6. Credits & Disclaimer

### AI & Development Credits
- **Google Gemini Models**: Powered by Google Gemini (`gemini-2.5-flash` via `google-genai`) for document layout segmentation, Sinhala swara transcription, targeted repair, and bilingual musicological commentary.
- **Google Antigravity**: Built with Google Antigravity as the agentic AI development environment/assistant.

### Dataset Credits & Disclaimer
The sample Sinhala swara notation images used for testing and evaluation in `data/dev/` and `data/test/` were sourced from Sri Lankan music notation websites, including sites such as:
- https://notationssinhala.blogspot.com/
- https://sudarshananotation.blogspot.com/

**Disclaimer:** We do not own any rights to the musical notations, compositions, or lyrics included in the test dataset. All copyrights and intellectual property belong to their respective creators, composers, publishers, and site owners. These materials are used strictly for non-commercial research, educational, and demonstration purposes.

### Music Theory & Output Disclaimer
The music theory assumptions, swara-to-Western mapping rules, rhythmic/taal validations, and generated outputs (including transcriptions, Western score renders, musicological commentary, and audio previews) produced by this pipeline have **not been 100% tested or verified**. Results may contain theoretical, rhythmic, or transcription inaccuracies and should be reviewed by a knowledgeable musician rather than treated as authoritative scores.

### Hackathon Proof-of-Concept (POC) Notice
This repository is a quick proof-of-concept built specifically for a hackathon under tight time constraints. As a result, many engineering, architectural, and verification practices followed here are provisional shortcuts made for rapid iteration and are planned to be cleaned up, modularized, and thoroughly validated later.
