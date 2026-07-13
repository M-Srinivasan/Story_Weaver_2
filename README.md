# Story Weaver — AI Novel & Image Generator

> A multi-agent AI system that writes a full novel — world, characters, and every chapter — from a single sentence. Powered locally by **Ollama** for lightning-fast inference and **ComfyUI** for cinematic cover and chapter image generation. Featuring a beautiful Flipbook UI, PDF exports, and live Server-Sent Events (SSE) streaming.

---

## ✨ What it does

1. **You type one sentence** describing a story idea.
2. **Seven AI agents go to work (Locally via Ollama):**
   - **Story Planner** — Builds the chapter-by-chapter outline.
   - **World Builder** — Designs the world, locations, and magical laws.
   - **Character Builder** — Creates every character with deep backstories.
   - **Scene Planner** (per chapter) — Maps out scene beats and emotional direction.
   - **Writing Agent** (per chapter) — Writes the full chapter prose.
   - **Validator** (per chapter) — Checks consistency and forces rewrites if agents break rules.
   - **Story Bible Updater** (per chapter) — Keeps continuity and memories alive.
3. **Cinematic Image Generation (Locally via ComfyUI):**
   - The AI acts as a Cinematic Director, reading the chapter and prompting ComfyUI to generate highly detailed illustrations and an epic book cover.
4. You watch each chapter appear **live** in a 3D realistic Flipbook UI.
5. Download your finished novel seamlessly as a fully formatted **PDF** (with images and typography embedded)!

## 🖥️ Stack

| Layer | Tech |
|-------|------|
| **LLM Inference** | Local Models via [Ollama](https://ollama.com/) (e.g. `qwen3:14b`) |
| **Image Inference** | Local Stable Diffusion via [ComfyUI](https://github.com/comfyanonymous/ComfyUI) |
| **Agent Framework** | Python + LiteLLM |
| **Backend** | Python + Flask |
| **Frontend** | Vanilla HTML / CSS / JS (stPageFlip Flipbook Engine) |
| **PDF Engine** | fpdf2 |

---

## ⚡ Quick Start (Local Setup)

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally with your chosen model (e.g., `ollama run qwen3:14b`).
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) installed and running locally on port `8188` (ensure your desired models/workflows match `image_z_image_turbo.json`).

### 1. Clone & Install
```bash
git clone https://github.com/M-Srinivasan/Story_Weaver_2.git
cd Story_Weaver_2

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Local Services
If your Ollama or ComfyUI instances are running on different IPs/Ports, update the variables at the top of `image_generator.py` and `app.py`:
```python
OLLAMA_API_BASE = "http://192.168.1.16:11434"
COMFYUI_URL = "http://192.168.1.16:8188"
OLLAMA_MODEL = "ollama/qwen3:14b"
```

### 3. Run the App
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser to start weaving!

---

## 📁 Project Structure

```text
Story_Weaver_2/
├── app.py                  # Flask server + SSE streaming
├── image_generator.py      # ComfyUI Image Generation logic
├── pdf_generator.py        # PDF formatting and compilation
├── story_planner.py        # Story outline agent
├── world_builder.py        # World creation agent
├── character_builder.py    # Character creation agent
├── scene_planner.py        # Per-chapter scene planning
├── writing_agent.py        # Per-chapter writing agent
├── story_validator.py      # Consistency checker
├── story_bible_updater.py  # Continuity updater
├── story_bible.py          # Story bible data model
├── context_composer.py     # Assembles context for each agent
├── templates/
│   └── index.html          # Web UI
├── static/
│   ├── style.css           # UI Styling
│   └── script.js           # Vanilla JS (Flipbook & SSE logic)
├── image_z_image_turbo.json # ComfyUI Workflow Schema
├── requirements.txt
└── README.md
```

---
*Built entirely for Local AI execution.*
