# Attractor 4.4 - Local Visual Recommendation Engine

**ITAI-2372 Artificial Intelligence Applications | Fall 2026 | Aleksei Polozov**

## Project Overview

This application ranks local images by visual similarity to user examples. Attractor uses positive, negative, and technical negative reference photos instead of text descriptions. I started this project in ITAI-1378 Computer Vision in Summer 2026. Between two courses, I tested more AI pipelines on my local GPU. For ITAI-2372, I created this interactive Streamlit web application and adapted the backend to connect with three ranking engines.

### Project History

|Stage|Work|
|-|-|
|Summer 2026 (ITAI-1378)|Created one Jupyter prototype with YOLO11x, Qwen2-VL JSON scoring, and ResNet50 with One-Class SVM.|
|August 5, 2026|Professor Patricia McManus recommended CLIP embeddings, teacher-student distillation, real negative examples, clean dependencies, and fair comparison on one dataset.|
|Between Courses|Expanded this prototype from 2 pipelines to 14 experimental versions. Tested CLIP, distillation, hybrid scoring, local patch details, and negative filtering.|
|Fall 2026 (ITAI-2372)|Created this Streamlit application. Updated backend code to manage reference folders, save user feedback, execute GPU analysis, and log evaluation metrics.|

Link to summer prototype: [ITAI-1378 Attractor](https://github.com/AlexPoloAI/Alex-Polo-AI-Portfolio/tree/main/ITAI_1378_Labs/Attractor_Project). That summer code is only my starting base, and my new work for this course is this interactive application. Python files keep Russian comments from my summer work, while this application interface and documentation are in English.

## Features

* Detects people with YOLO11x and crops person regions (uses full image when YOLO detects no person).
* Calculates CLIP visual embeddings locally on NVIDIA CUDA without cloud APIs.
* Supports three active ranking engines: P3 (CLIP Contrastive with logistic regression), P6 (Multi-Interest K-means clusters), and P8 (Elements local patch scanner).
* Allows every user to select one ranking engine, inspect score parts, and review images in Streamlit.
* Saves user feedback (`Like`, `Dislike`, `Bad crop`, `Skip`), imports new local photos, and starts GPU re-ranking manually.
* Displays 128 x 128 JPEG previews in browser while original photos stay on local disk.
* Separates semantic negative examples and technical bad crops in two folders.
* Stores older experimental pipelines in notebook archive without needing them for standard runs.

## Workflow

```mermaid
flowchart LR
  A\[Local images and references] --> B\[YOLO crop preparation]
  B --> C\[CLIP GPU embeddings]
  C --> D\[P3 / P6 / P8 ranking]
  D --> E\[Streamlit results]
  E --> F\[User feedback]
  F --> A
```

## Repository Structure

```text
Attractor-AI/

&#x20; README.md

&#x20; requirements.txt

&#x20; notebooks/

&#x20;   attractor\_main\_V4.4\_FINAL.ipynb

&#x20;   attractor\_app\_v44.py

&#x20; docs/

&#x20;   Attractor\_Final\_Project\_ITAI2372\_FINAL\_ver.pdf```

Data folders contain only empty `.gitkeep` files. Output folders appear locally after execution. This repository contains no personal photos, image crops, private labels, model weights, or feedback journals.

## Setup Instructions (Windows / NVIDIA CUDA)

1. Clone this repository or download and extract that archive. Install Python 3.12 and one NVIDIA CUDA driver. Conda is optional, but it helps to manage packages.
2. Open one terminal in this repository root folder, then create and activate one environment:

```powershell
conda create -n attractor python=3.12 -y
conda activate attractor
```

3. Install one CUDA build of PyTorch and torchvision from official page: https://pytorch.org/get-started/locally/ . Next, install remaining libraries:

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.\_\_version\_\_); print(torch.cuda.is\_available())"
```

That last command needs to print `True` for GPU runs. I tested this code on Windows with Python 3.12.13 and one NVIDIA RTX 5090. Exact package versions can vary on other GPUs or operating systems.

4. Download model weights one time with internet connection. Follow every model license. After this step, this application works offline with local weights and uses no cloud inference:

```powershell
cd notebooks
python -c "from ultralytics import YOLO; YOLO('yolo11x.pt')"
python -c "from transformers import CLIPModel, CLIPProcessor; m='openai/clip-vit-large-patch14'; CLIPProcessor.from\_pretrained(m); CLIPModel.from\_pretrained(m)"
```

Place `yolo11x.pt` inside `notebooks/`, and store CLIP model in local Hugging Face cache. Official model pages: https://docs.ultralytics.com/models/yolo11/ and https://huggingface.co/openai/clip-vit-large-patch14 .

5. Add your own JPG, JPEG, or PNG images into these folders:

|Folder in `data/`|Purpose|
|-|-|
|`01\_my\_taste\_profiles`|Positive reference photos (prefer at least 5 different examples)|
|`00\_negative\_taste\_profiles`|Optional unwanted visual examples|
|`00\_technical\_negative\_profiles`|Optional blurry or unsuitable crops|
|`03\_persons\_pics`|Candidate photos to rank|
|`04\_tmp\_crops`|Optional existing crop folder (leave empty for new photos)|
|`17\_evaluation`|Optional local ground-truth CSV with SHA-256 hashes (leave empty if unavailable)|

Do not place identical files in conflicting reference folders, and use one unique filename for every source image. You can also import images directly inside **Profiles \& feedback** tab in this web application.

6. From `notebooks/` folder, start this Streamlit application:

```powershell
python -m streamlit run attractor\_app\_v44.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501 in browser. Navigate to **Processing -> Run GPU analysis** after adding references and candidates. One fresh installation starts with no saved rankings, so you can import files and start first analysis from UI. You can also open `attractor\_main\_V4.4\_FINAL.ipynb` in `notebooks/` and click **Run All**.

7. Select P3, P6, or P8 in sidebar to view rankings. Review cards, save feedback, and start GPU analysis again to update scores. Scores do not change until you start one new GPU run.

## Technologies Used

Python, PyTorch, CUDA, Ultralytics YOLO11x, Hugging Face Transformers, CLIP, scikit-learn, NumPy, OpenCV, Pillow, Jupyter Notebook, Streamlit.

## Research Results

|Engine|Precision@10|Recall@20|AP|Stage Time (seconds)|
|-|-:|-:|-:|-:|
|P3|70%|88.9%|0.8620|1.712|
|P6|80%|88.9%|0.7905|0.716|
|P8|60%|100%|0.8703|12.519|

This final v4.4 run used 61 source photos, 262 crops, 35 positive references, and 29 negative references (8 semantic and 21 technical). Recall@20 measures 9 verified target images after excluding one known control image. This test set is small, and some reference sources overlap with candidate sources. Stage times measure only ranking stage because P6 reuses saved CLIP vectors. New UI feedback was tested after this run, so this table displays scores before those new feedback clicks. If you execute this application on one new personal folder without ground-truth labels, it creates rankings without historical target metrics.

## Reflection and Future Work

No single engine performed best on every metric. Keeping three engines allows every user to select speed (P6), balanced global style (P3), or fine-grained details (P8). Future updates will add new specialized algorithms, larger independent test sets, better quality filters, and support for more media sources.

## Privacy and Usage Notes

This repository stores only source code and summary metrics. Personal photos, raw outputs, embeddings, and model weights are excluded from Git. Use only images that you have permission to process, bind Streamlit to `127.0.0.1`, and clear notebook outputs before pushing changes. External libraries and pretrained models follow their own licenses.

