# Prodigy InfoTech — Generative AI Internship (Track: GA)

This repo contains solutions for all 5 tasks, structured to run locally in **VS Code** (no Google Colab needed).

```
GenerativeAI-Internship/
├── Task-01-Text-Generation-GPT2/
├── Task-02-Image-Generation/
├── Task-03-Markov-Chain/
├── Task-04-Pix2Pix/
├── Task-05-Neural-Style-Transfer/
├── requirements.txt
└── README.md   <-- you are here
```

---

## 1. One-time setup in VS Code

### Step 1 — Install prerequisites
- Install **Python 3.10+** from python.org (check "Add to PATH" during install).
- Install **VS Code** from code.visualstudio.com.
- In VS Code, install the **Python extension** (Microsoft) from the Extensions tab (Ctrl+Shift+X).
- Install **Git** from git-scm.com (needed for GitHub).

### Step 2 — Open the project folder
`File > Open Folder` → select `GenerativeAI-Internship`.

### Step 3 — Create a virtual environment
Open a terminal in VS Code: `` Ctrl+` `` (backtick), then run:

```bash
python -m venv venv
```

Activate it:
- **Windows (PowerShell):** `venv\Scripts\Activate.ps1`
- **Windows (cmd):** `venv\Scripts\activate.bat`
- **Mac/Linux:** `source venv/bin/activate`

You'll know it worked because your terminal prompt now starts with `(venv)`.

> In VS Code, also press `Ctrl+Shift+P` → "Python: Select Interpreter" → pick the one inside `venv`. This makes IntelliSense/debugging use the right environment.

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```
This installs everything needed for all 5 tasks (it's a big download — PyTorch alone is ~2GB. Get comfortable, grab a coffee).

### Step 5 — Run any task
Each task folder has its own `README.md` with the exact command. General pattern:
```bash
cd Task-01-Text-Generation-GPT2
python generate.py
```
Click the ▶️ "Run" button top-right in VS Code, or just run `python filename.py` in the terminal — both work.

**Important note on hardware:** Tasks 2 and 4 (image generation, pix2pix) are heavy. They'll run on CPU but slowly (minutes instead of seconds). If your laptop has an NVIDIA GPU, install the CUDA-enabled PyTorch build from https://pytorch.org/get-started/locally/ for a huge speedup. Otherwise, CPU works — just be patient, especially on Task 2.

---

## 2. How to push everything to GitHub

### Step 1 — Create the repo on GitHub
Go to github.com → click **+** (top right) → **New repository** → name it e.g. `prodigy-genai-internship` → **don't** check "Add a README" (you already have one) → **Create repository**.

### Step 2 — Initialize Git locally
In the VS Code terminal, from inside `GenerativeAI-Internship/`:

```bash
git init
git add .
git commit -m "Initial commit: all 5 GenAI internship tasks"
```

### Step 3 — Connect to GitHub and push
Copy the repo URL GitHub just gave you (looks like `https://github.com/yourusername/prodigy-genai-internship.git`), then:

```bash
git remote add origin https://github.com/yourusername/prodigy-genai-internship.git
git branch -M main
git push -u origin main
```

- First push will ask you to log in — either a browser popup (recommended) or a Personal Access Token if prompted for a password (GitHub no longer accepts your account password directly; generate a token at Settings → Developer settings → Personal access tokens).

### Step 4 — Future updates
Whenever you make changes:
```bash
git add .
git commit -m "Describe what you changed"
git push
```

### A few Git tips
- `git status` — see what's changed before committing.
- Add a `.gitignore` (included below) so `venv/`, model checkpoints, and generated images don't bloat your repo.
- Commit after finishing **each task** separately (`git commit -m "Complete Task-01"`) — it looks better than one giant commit and it's what most reviewers expect.

---

## 3. Task-by-task summary

| Task | Folder | What it does |
|---|---|---|
| 01 | Text Generation with GPT-2 | Fine-tune/generate text using GPT-2 via HuggingFace `transformers` |
| 02 | Image Generation | Generate images from text prompts using Stable Diffusion (`diffusers`) |
| 03 | Markov Chains | Pure-Python statistical text generator, no ML libraries needed |
| 04 | Pix2Pix (cGAN) | Image-to-image translation trained on paired data (e.g. facades dataset) |
| 05 | Neural Style Transfer | Blend the style of one image with the content of another using VGG19 |

Start with **Task-03** (no downloads, runs instantly) to confirm your setup works, then move to the others in order.
