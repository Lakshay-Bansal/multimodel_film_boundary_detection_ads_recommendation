# Multimodal Film Boundary Detection & Advertisement Recommendation

An end-to-end computer vision and multimodal NLP pipeline designed for intelligent, non-disruptive advertisement insertion in full-length movies.

The system automatically detects optimal scene boundaries and transition points using neural shot boundary detection (`TransNetV2`), extracts 30-second contextual clips preceding candidate ad breaks, generates rich visual descriptions via multimodal Vision-LLMs (OpenRouter free vision API with an automatic local `Salesforce/blip-image-captioning-large` fallback, or optional self-hosted Video-LLaVA), and semantically aligns and recommends the most contextually relevant advertisements using dense sentence embeddings (`BAAI/bge-small-en`) and cosine similarity. It also features a built-in responsive GUI video player demonstrating seamless ad insertion during playback.

---

## 📌 Table of Contents

- [System Architecture](#-system-architecture)
- [Models & APIs Used](#-models--apis-used)
- [Project Features](#-project-features)
- [Directory Structure](#-directory-structure)
- [Prerequisites & Environment Setup](#-prerequisites--environment-setup)
- [Step-by-Step Run Guide](#-step-by-step-run-guide)
  - [Step 1: Scene & Boundary Detection](#step-1-scene--boundary-detection)
  - [Step 2: Context Clip Extraction](#step-2-context-clip-extraction)
  - [Step 3: Generate Multimodal Descriptions](#step-3-generate-multimodal-descriptions)
  - [Step 4: Semantic Ad-to-Scene Matching](#step-4-semantic-ad-to-scene-matching)
  - [Step 5: Run Interactive Video Player Demo](#step-5-run-interactive-video-player-demo)
- [Configuration & Hyperparameters](#-configuration--hyperparameters)
- [Research Foundations](#-research-foundations)
- [License](#-license)

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Raw Full-Length Movie (.mp4 / .mkv)"] --> B["Shot Boundary Predictions (TransNetV2)"]
    B --> C["Filter Scenes by Threshold & Duration\n(threshold_scenes_transnetv2.py)\n- Buffer first 30m & final credits\n- Ensure natural narrative break"]
    C --> D["Scene Boundary Timestamps & Frames"]
    D --> E["Extract 30-Sec Pre-Boundary Clips\n(extract_30s_back_clip.py)"]
    
    E --> F["Scene Clips (result/*_scene_clips)"]
    G["Raw Ad Video Repository (Ads/)"] --> H["Ad Video Files"]
    
    F --> I["Multimodal Keyframe Captioning\n(hf_video_captioning.py)\n1. OpenRouter Vision API\n2. Local BLIP Fallback\n3. Optional Video-LLaVA"]
    H --> I
    
    I --> J["scene_description.csv"]
    I --> K["ads_description.csv"]
    
    J --> L["Embedding Generation & Semantic Matching\n(mapping_scene_with_ads.py)\nModel: BAAI/bge-small-en + Cosine Sim"]
    K --> L
    
    L --> M["Optimal Scene-to-Ad Mapping Index"]
    M --> N["Interactive Streaming Player Demo\n(video_player.py)\n- Plays movie\n- Auto-inserts ad at break\n- Resumes playback"]
```

---

## 🧠 Models & APIs Used

| Pipeline Stage | Model / API | Module | Role & How It Works |
|---|---|---|---|
| **1. Shot Boundary Detection** | **TransNetV2** (`soCzech/TransNetV2`) | [`src/threshold_scenes_transnetv2.py`](./src/threshold_scenes_transnetv2.py) | Neural shot transition detector (`frame_pred` & `all_frame_pred` heads) and `TransNetV2.visualize_predictions` `.vis.png` generator. If precomputed `.predictions.txt` is missing, falls back to OpenCV duration-based buffered break detection. |
| **2. Cloud Vision Captioning (Primary)** | **OpenRouter Chat Completions API** (`https://openrouter.ai/api/v1/chat/completions`) | [`src/hf_video_captioning.py`](./src/hf_video_captioning.py) | Samples 3 evenly spaced JPEG keyframes per 30s clip and queries `nvidia/nemotron-3.5-super-vl:free` (with automatic retry and fallback to `google/gemma-4-26b-a4b-it:free` and `google/gemma-4-31b-it:free`). |
| **2b. Local Vision Captioning (Fallback / Offline)** | **`Salesforce/blip-image-captioning-large`** (`BLIP`, ~446M params) | [`src/hf_video_captioning.py`](./src/hf_video_captioning.py) | Runs locally via Hugging Face `transformers` (`BlipProcessor` + `BlipForConditionalGeneration`) on CPU/GPU whenever OpenRouter is unavailable, rate-limited, or unconfigured. |
| **2c. Legacy Video Captioning (Optional)** | **Video-LLaVA Microservice** (`VIDEO_LLAVA_URL`) | [`src/hf_video_captioning.py`](./src/hf_video_captioning.py) | Optional self-hosted HTTP `POST` endpoint accepting raw `.mp4` video files directly when no OpenRouter key is used. |
| **3. Semantic Embedding & Ad Matching** | **`BAAI/bge-small-en`** (384-dim) + Cosine Similarity | [`src/mapping_scene_with_ads.py`](./src/mapping_scene_with_ads.py) | Encodes cleaned scene and ad descriptions with mean-pooled `AutoModel` embeddings and selects the highest cosine-similarity ad (`np.argmax`) per scene break via `scikit-learn`. |
| **4. Media Processing & GUI** | **OpenCV**, **Pillow**, **Tkinter** | [`src/extract_30s_back_clip.py`](./src/extract_30s_back_clip.py), [`src/video_player.py`](./src/video_player.py) | Extracts 30s pre-boundary clips, overlays frame/time metadata, renders the responsive desktop player, and switches seamlessly between movie and ad playback. |

---

## ✨ Project Features

- **Neural Scene Boundary Detection**: Eliminates jarring ad mid-dialogue interruptions by identifying natural visual shot cuts with TransNetV2 and applying configurable temporal exclusion buffers.
- **Context-Aware Pre-Roll Extraction**: Automatically cuts 30-second context windows leading up to each break point for deep multimodal inspection.
- **Multimodal Video Captioning**: Samples keyframes and translates dynamic visual elements into rich natural language descriptions via OpenRouter free vision models or local Hugging Face BLIP (with optional Video-LLaVA microservice support).
- **Contextual Ad Recommendation**: Encodes scene and ad semantics into dense 384-dim vector spaces via `BAAI/bge-small-en`, matching ads that resonate with scene tone, themes, and objects.
- **Interactive Simulation Player**: A responsive Tkinter + OpenCV media player with time scrubbing, frame tracking, dynamic ad injection, mid-ad skip (`Next scene`), and real-time inspector for scene and ad descriptions.

---

## 📂 Directory Structure

```text
multimodel_film_boundary_detection_ads_recommendation/
├── Ads/                                # Repository of candidate advertisement video files
│   └── ads_description.csv             # Generated multimodal descriptions for all ads
├── assets/                             # Documentation screenshots
│   └── video_player_ui.jpg             # Interactive video player UI preview
├── Movie/                              # Movie datasets, TransNetV2 predictions & cut files
│   ├── Kung Fu Panda (2008)/           # Processed frames, scene timestamps & predictions
│   └── Spiderman 1/                    # Predictions, visualizations & boundary frames
├── Research Paper/                     # Academic literature foundational to this implementation
├── result/                             # All generated per-movie outputs
│   └── <movie_name>_scene_clips/       # Clips, boundary files, descriptions & visualization
│       ├── 1_<frame>.mp4               # Extracted 30s pre-boundary clips
│       ├── <movie_name>.theshold_scenes.txt
│       ├── <movie_name>.theshold_scenes_final.txt
│       ├── <movie_name>.theshold_scenes_timestamp.txt
│       ├── <movie_name>.vis.png        # TransNetV2-style boundary grid visualization
│       └── scene_description.csv       # Multimodal descriptions for each clip
├── obselete_code/                      # Prototype & PoC scripts (PySceneDetect, Ollama, LLaMA-3)
│   └── README.md                       # Comprehensive documentation for legacy code
├── src/                                # Core processing pipeline modules
│   ├── extract_30s_back_clip.py        # Extracts 30-sec video clips preceding scene cuts
│   ├── hf_video_captioning.py          # OpenRouter Vision API + local BLIP captioning engine
│   ├── mapping_scene_with_ads.py       # Embeds descriptions & performs cosine similarity matching
│   ├── scene_description.py            # Generates descriptions for scene clips
│   ├── threshold_scenes_transnetv2.py  # Filters TransNetV2 predictions & generates .vis.png
│   ├── utils.py                        # Timecode and frame conversion utilities
│   └── video_player.py                 # Responsive interactive GUI player with ad insertion
├── ads_description.py                  # Incrementally generates descriptions for ads into Ads/
├── main.py                             # Unified pipeline runner for single movie execution
├── requirements.txt                    # Project Python package dependencies
```

---

## ⚙️ Prerequisites & Environment Setup

### 1. System Requirements
- **OS**: Windows 10/11, macOS, or Linux.
- **Python**: Python 3.10, 3.11, or 3.12.
- **Hardware**: GPU recommended for embedding inference; CPU works out-of-the-box.

### 2. Clone the Repository
```bash
git clone https://github.com/Lakshay-Bansal/multimodel_film_boundary_detection_ads_recommendation.git
cd multimodel_film_boundary_detection_ads_recommendation
```

### 3. Create and Activate a Virtual Environment

**Using `venv` (Windows PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Using `venv` (Linux/macOS):**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Using Conda:**
```bash
conda create -n film_ads python=3.12 -y
conda activate film_ads
```

### 4. Install Dependencies
*(Requires `git` on PATH to install `transnetv2` from GitHub along with `tensorflow` and `ffmpeg-python`.)*
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure Vision API Key (Free Inference)
The pipeline generates rich multimodal descriptions for video clips without requiring self-hosted GPU servers by using free multimodal vision APIs:

1. **Option A: OpenRouter Free Multimodal Vision (Recommended)**
   Get a free API key at 👉 **[https://openrouter.ai/keys](https://openrouter.ai/keys)**
   Add to your `.env` file:
   ```env
   OPEN_ROUTER_API=sk-or-v1-your_openrouter_key_here
   OPENROUTER_VISION_MODEL=nvidia/nemotron-3.5-super-vl:free
   ```

2. **Option B: Local Hugging Face BLIP Fallback (`transformers`)**
   If OpenRouter is rate-limited or unavailable, the pipeline automatically falls back to running the configured Hugging Face BLIP model locally via `transformers`:
   ```env
   HF_MODEL=Salesforce/blip-image-captioning-large
   HF_NUM_FRAMES=3
   ```

3. **Option C: Self-Hosted Video-LLaVA Microservice**
   Optionally set `VIDEO_LLAVA_URL=http://<IP>:8084/describe_video` in `.env`.

> [!IMPORTANT]
> If `OPEN_ROUTER_API` is omitted or temporarily rate-limited, the pipeline automatically falls back to running `Salesforce/blip-image-captioning-large` locally via `transformers`. If captioning still fails (e.g., invalid video or missing local dependencies), the pipeline stops immediately with an explicit error rather than writing dummy placeholder descriptions.

### 6. Quick End-to-End Setup & Test Checklist
Follow these steps after cloning the repository to test the full pipeline from scratch:

1. **Create `.env` from the template** (optional if using local BLIP only):
   ```powershell
   copy .env.example .env
   ```
   *(Add `OPEN_ROUTER_API` in `.env` if you want cloud vision captioning; otherwise local BLIP runs automatically.)*
2. **Add your movie file** into `Movie/` (e.g., `Movie/my_movie.mp4`).
3. **Add candidate ad `.mp4` files** into `Ads/` and build your local ad inventory CSV:
   ```powershell
   python ads_description.py --force
   ```
   *(Note: Any pre-existing `Ads/ads_description.csv` references the author's original local paths, so regenerating it updates `video_path` to your local `Ads/` files.)*
4. **Run the end-to-end pipeline and launch the player**:
   ```powershell
   python main.py "my_movie.mp4" --play
   ```
   *(Add `--images` if you also want TransNetV2 `<movie_name>.vis.png` output inside `result/<movie_name>_scene_clips/`.)*
5. **Verify in the GUI Player**: Click **`Load video`**, select `Movie/my_movie.mp4`, and watch the movie play 5 seconds into the first boundary where the matched ad automatically plays—or click **`Next scene`** anytime to jump between boundaries.

---

## 🚀 Unified Pipeline Execution (`main.py`)

The easiest way to execute the entire end-to-end operation for a single movie file is using [`main.py`](./main.py), which orchestrates your modular logic in [`src/`](./src/):

```bash
# Run pipeline on a movie with default parameters:
python main.py "Spiderman 1.mkv"

# Run pipeline on another movie:
python main.py "Kung Fu Panda (2008).mp4"

# Custom shot length or TransNetV2 threshold:
python main.py "Spiderman 1.mkv" --shot-size 50 --threshold 0.75

# Run pipeline and immediately launch the interactive video player GUI demo:
python main.py "Spiderman 1.mkv" --play

# Generate scene boundary preview images alongside pipeline execution:
python main.py "Spiderman 1.mkv" --images
```

### CLI Parameters & Flags:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `movie_name` | Positional | `"Spiderman 1.mkv"` | Target movie filename (e.g. `'Spiderman 1.mkv'` or `'Kung Fu Panda (2008).mp4'`). |
| `--shot-size` | `int` | `50` | Minimum shot length in frames to qualify as a cut candidate. |
| `--threshold` | `float` | `0.7` | TransNetV2 cut probability threshold. |
| `--play` | Flag | `False` | Launch interactive desktop video player GUI after processing completes. |
| `--images` | Flag | `False` | Generate TransNetV2-style `<movie_name>.vis.png` boundary visualization in `result/<movie_name>_scene_clips/`. |

---

## 🔬 Modular Step-by-Step Run Guide

If you prefer executing individual pipeline components manually:

### Step 1: Scene & Boundary Detection
Filter raw TransNetV2 model frame predictions to identify suitable ad-break timestamps (or automatically inspect video duration if `.predictions.txt` is not present):
```bash
python -c "from src.threshold_scenes_transnetv2 import generate_threshold_scenes; generate_threshold_scenes('<movie_name>')"
```
- **Inputs**: `Movie/<movie_name>.predictions.txt` (or `Movie/<movie_name>` video stream fallback)
- **Outputs** (saved in `result/<movie_name>_scene_clips/`):
  - `<movie_name>.theshold_scenes.txt`: Array of `[start_frame, end_frame]` pairs.
  - `<movie_name>.theshold_scenes_final.txt`: Final boundary frames used for clipping & playback.
  - `<movie_name>.theshold_scenes_timestamp.txt`: Timestamped boundaries.

---

### Step 2: Context Clip Extraction & Boundary Visualization
Extract 30-second context subclips immediately preceding each identified boundary:
```bash
python -c "from src.extract_30s_back_clip import generate_30s_back_scene_clips; generate_30s_back_scene_clips('<movie_name>')"
```
- **Inputs**: Video file (`Movie/<movie_name>`) and boundary frames (`result/<movie_name>_scene_clips/<movie_name>.theshold_scenes_final.txt`).
- **Outputs**: Saved in `result/<movie_name>_scene_clips/` as numbered MP4 files (`1_<frame>.mp4`, `2_<frame>.mp4`, etc.).

To generate the TransNetV2-style boundary visualization (`<movie_name>.vis.png` with green single-frame and blue all-frame prediction bars above each frame):
```bash
python -c "from src.threshold_scenes_transnetv2 import generate_scene_vis; generate_scene_vis('<movie_name>')"
```
- Saves `<movie_name>.vis.png` inside `result/<movie_name>_scene_clips/`.

---

### Step 3: Generate Multimodal Descriptions

#### 3a. Describe Advertisements:
```bash
python ads_description.py
```
- Scans `Ads/` recursively for MP4 ad files, extracts keyframes, generates captions via the configured vision provider (OpenRouter or local `transformers` BLIP fallback), and saves to `Ads/ads_description.csv`.
- **Incremental updates**: By default, existing entries in `Ads/ads_description.csv` are preserved and only newly added `.mp4` files are captioned and appended.
- **Targeted folder / re-captioning**: Use `--ads-dir` (e.g. `python ads_description.py --ads-dir Ads/Indian_Ads`) to process a specific subfolder while keeping existing entries from other folders, and add `--force` to overwrite descriptions for those matching files.
- Optional flags: `python ads_description.py --model Salesforce/blip-image-captioning-large --frames 3`

#### 3b. Describe Scene Clips:
```bash
python -c "from src.scene_description import generate_scene_desc; generate_scene_desc('<movie_name>')"
```
- Scans context clips in `result/<movie_name>_scene_clips/`, requests visual captions via the configured vision API (OpenRouter or Hugging Face), and saves them directly to `result/<movie_name>_scene_clips/scene_description.csv`. If captioning fails, it raises an error immediately so issues can be inspected and resolved.

---

### Step 4: Semantic Ad-to-Scene Matching
Evaluate semantic similarity between scene context descriptions and ad inventory:
```bash
python src/mapping_scene_with_ads.py
```
- Generates 384-dimensional text embeddings using `BAAI/bge-small-en`.
- Computes cosine similarity matrices between all ads and scene clips.
- Selects the argmax ad index for each scene break.

---

### Step 5: Run Interactive Video Player Demo
Launch the desktop media player directly on already-saved boundary and description files (without re-running detection or captioning):
```bash
python src/video_player.py "<movie_name>"
```
Or launch it automatically at the end of the pipeline:
```bash
python main.py "<movie_name>" --play
```

#### Player Interface Layout (Annotated Guide):

![Interactive Video Player UI](./assets/video_player_ui.jpg)

```text
+-----------------------------------------------------------------------+------------------------+
| [1] Video Player                          Frame: 137464, Time: 01:35  | [2] Scene Boundary     |
|                                                                       | 66732                  |
|                    Main Movie / Inserted Ad Viewport                  | 90308                  |
|                 (Auto-pauses movie & plays matched ad                 | 113884                 |
|                     when boundary frame is reached)                   | 137460                 |
+-----------------------------------------------------------------------+------------------------+
| [3] Video Buttons                                                                              |
|  [Load video]  [Next scene]  [Back 30s]  [Next 30s]  [pause]  [play]                           |
+------------------------------------------------------------------------------------------------+
| Description                                                                                    |
| +--------------------------------------------+ +---------------------------------------------+ |
| | [4] Scene Description                      | | [5] ads Description                         | |
| | Visual description of the 30s context clip | | Description of the semantically matched ad  | |
| | preceding the current boundary frame.      | | selected for this scene break.              | |
| +--------------------------------------------+ +---------------------------------------------+ |
+------------------------------------------------------------------------------------------------+
```

| Section | Name | Purpose & Usage |
|---|---|---|
| **[1]** | **Video Player** | Displays the movie stream with live `Frame` and `Time` (`HH:MM:SS`) overlaid in the top-right. When playback hits a boundary frame, it pauses the movie, plays the matched ad in-place, and then resumes. |
| **[2]** | **Scene Boundary** | Lists all detected ad-break frame numbers (one per line) loaded from `*.theshold_scenes_final.txt`. |
| **[3]** | **Video Buttons** | **`Load video`**: Open `Movie/<movie_name>` (starts 5s before the first boundary). **`Next scene`**: Jump 5s before the next boundary (also skips an active ad mid-playback) and refresh descriptions. **`Back 30s` / `Next 30s`**: Scrub 30 seconds. **`pause` / `play`**: Control playback. |
| **[4]** | **Scene Description** | Shows the multimodal visual description of the 30s clip leading up to the active boundary (`scene_description.csv`). |
| **[5]** | **ads Description** | Shows the description of the highest-similarity advertisement matched to the active scene (`Ads/ads_description.csv`). |

#### How to Play & Verify Ad Insertion:
1. **Launch the Player**: Run either command above. The player loads the detected boundary frames from `result/<movie_name>_scene_clips/<movie_name>.theshold_scenes_final.txt`, scene descriptions from `result/<movie_name>_scene_clips/scene_description.csv`, and ad mappings against `Ads/ads_description.csv`.
2. **Load the Movie File**: Click the **`Load video`** button in the player UI and select `Movie/<movie_name>` in the file dialog.
3. **Watch Automatic Ad Insertion**: Playback automatically starts **5 seconds before the first detected scene boundary** (with live frame number and timestamp overlaid in the top-right) so you can see the scene context leading into the ad. When the movie reaches the exact boundary frame, the player automatically pauses the movie, plays the semantically matched advertisement video in the same window, updates the **Scene Description** and **ads Description** panes for the next boundary, and resumes movie playback.
4. **Navigate & Verify All Boundaries**:
   - **`Next scene`**: Jump **5 seconds before** the next detected scene boundary (even while an ad is currently playing, skipping the rest of the ad) and update the Scene Description and Recommended Ad panes.
   - **`Back 30s` / `Next 30s`**: Scrub 30 seconds backward or forward around a boundary.
   - **`pause` / `play`**: Pause or resume playback at any point.
   - **Scene Boundary List**: Right-hand scrollable pane listing all detected boundary frame indices.
   - **Scene Description / ads Description Panes**: Bottom panes displaying the active scene context description and the matched advertisement description.

---

## 🔧 Configuration & Hyperparameters

In [`src/threshold_scenes_transnetv2.py`](./src/threshold_scenes_transnetv2.py):
- `threshold = 0.7`: TransNetV2 probability threshold for shot transition classification.
- `shot_size = 50`: Minimum frame duration for a distinct continuous shot.
- `start > 43164`: Exclusion offset (e.g., skips first ~30 minutes at 24 FPS to avoid opening scenes).
- `len(predictions) - 43164`: Exclusion offset for end credits.

In [`src/mapping_scene_with_ads.py`](./src/mapping_scene_with_ads.py):
- `model_name = "BAAI/bge-small-en"`: Hugging Face transformer model used for dense semantic embeddings.


---

## 📚 Research Foundations

The architectures and heuristics in this repository are based on foundational literature archived in [`Research Paper/`](./Research%20Paper/):
- **TransNet V2**: *An Effective Deep Network Architecture for Fast Video Shot Transition Detection*.
- **DEEP-AD**: *A Multimodal Temporal Video Segmentation Framework for Online Video Advertising*.
- **Local-to-Global Movie Scene Segmentation (SceneSeg)**.
- **Boundary-aware Self-supervised Learning for Video**.
- **Video-LLaVA / Video-LLaMA**: Multimodal Foundation Models for Video Understanding.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.
