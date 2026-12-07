# Runbook

Commands to set up, run and verify the project on Windows (PowerShell), in order.
Run everything from the repo root unless a step says otherwise.

For the reasoning behind any of this, see `README.md` and `explanations/`. For the manual
test checklist, see `TESTING.md`.

---

## 1. First-time setup (fresh machine or fresh clone)

### 1.1 Prerequisites

| Tool | Version used | Check |
|---|---|---|
| Git | any recent | `git --version` |
| Python | **3.11** (matches `Dockerfile.api` and CI) | `py -0` should list `-V:3.11` |
| Node.js | 22 LTS | `node --version` |
| Docker Desktop | any recent, running | `docker info` |
| NVIDIA driver | any recent (CUDA runtime ships inside the torch wheel) | `nvidia-smi` |

### 1.2 Clone

```powershell
git clone https://github.com/Ad1roxx/aspect-based-sentiment-analysis.git
cd aspect-based-sentiment-analysis
```

### 1.3 Python environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt
```

`requirements.txt` already points pip at PyTorch's CUDA 12.6 index, so this installs
`torch==2.13.0+cu126` directly. It is a multi-GB download.

Verify the GPU is visible:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**Expect:** `2.13.0+cu126 True NVIDIA GeForce RTX 4060 Laptop GPU`

### 1.4 Frontend dependencies

```powershell
cd frontend
npm ci
cd ..
```

`npm ci` installs exactly what `package-lock.json` pins. Use `npm install` only when changing
dependencies on purpose.

### 1.5 Data

```powershell
python scripts\download_data.py
```

**Expect:** five files in `data\raw\` (two SemEval-2014, three MAMS-ACSA), each checksum-verified.
Safe to re-run; it skips files that are already present and valid.

### 1.6 Train the model

```powershell
python ml\src\train.py --extra-data relabelled --pooling attention --class-weights sqrt-inverse --eval-test --register
```

These flags reproduce the shipped model. Leaving any of them out trains a weaker variant.

**Expect** (about 5 minutes on an RTX 4060):

- final line before saving: `test macro_f1=0.6379` (README reports 0.638)
- `saved to ...\ml\models\absa-distilbert`
- `registered absa-distilbert version N` (N is 1 on a fresh `ml\mlflow.db`, and goes up by one
  for each `--register` run)

### 1.7 Verify

```powershell
pytest
```

**Expect:** `147 passed`. CI runs `pytest -m "not integration"` (125 tests), which needs no GPU,
no model and no network; the other 22 need the trained model from step 1.6.

---

## 2. Daily use

Activate the venv first in every new terminal: `.\.venv\Scripts\Activate.ps1`

### Option A: local, three terminals

```powershell
# terminal 1: the API
uvicorn api.main:app --reload --port 8000

# terminal 2: the React page
cd frontend
npm run dev

# terminal 3: MLflow UI (optional)
mlflow ui --backend-store-uri sqlite:///ml/mlflow.db --workers 1
```

| What | URL |
|---|---|
| React page (dev) | http://127.0.0.1:5173 |
| API docs (Swagger) | http://127.0.0.1:8000/docs |
| MLflow UI | http://127.0.0.1:5000 |

Stop each with `Ctrl+C`.

### Option B: Docker, everything at once

```powershell
docker compose up --build -d
```

| What | URL |
|---|---|
| React page | http://localhost:8080 |
| API docs | http://localhost:8000/docs |

```powershell
docker compose ps        # both up, api shows (healthy)
docker compose logs api  # API logs
docker compose down      # stop and remove the containers
```

The API image copies `ml\models\absa-distilbert\` in at **build** time, so step 1.6 must have
run first, and you must rebuild (`--build`) after retraining. The image uses CPU torch, not CUDA.

---

## 3. Smoke test the API

With the API running (either option):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/model-info
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' `
  -Body '{"text":"The pasta was incredible but the waiter ignored us."}' |
  Select-Object -ExpandProperty aspects | Format-Table aspect, label, confidence
```

**Expect:**

- `/health` returns `status: ok`, `model_loaded: True`
- `/predict` returns food **positive** (~0.99), service **negative** (~0.95), the other three
  **absent**

---

## 4. Expected noise (not errors)

- **`DistilBertModel LOAD REPORT ... vocab_transform / vocab_projector UNEXPECTED`** when the
  model loads. The pretrained checkpoint carries a masked-LM head we don't use.
- **MLflow warnings during `--register`** about CloudPickle, output type hints, and the `+cu126`
  version label. Informational only.
- **`StarletteDeprecationWarning`** in pytest output. Comes from inside FastAPI/MLflow.
- **`mlflow ui` on Windows:** `OSError [WinError 10022]` / "Child process died" if you omit
  `--workers 1`. See `TESTING.md` section 1.

---

## 5. Common problems

| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or skip activation and call `.\.venv\Scripts\python.exe` directly |
| `python` opens the Microsoft Store, or the wrong Python runs | Settings → Apps → Advanced app settings → App execution aliases → turn off `python.exe` / `python3.exe`. Use `py -3.11` |
| `torch.cuda.is_available()` is `False` | Check `nvidia-smi` works; check `torch.__version__` ends in `+cu126`. If it doesn't, the CPU wheel got installed: `pip install --force-reinstall -r requirements.txt` |
| API fails with `FileNotFoundError ... Train first` | Run step 1.6 |
| Integration tests skipped or failing on a missing model | Run step 1.6 |
| React page loads but every request fails | The API isn't running on port 8000, or its origin isn't allowed. The frontend reads `VITE_API_URL` (default `http://127.0.0.1:8000`, see `frontend\.env.example`); the API allows origins from `ALLOWED_ORIGINS` (defaults cover the dev and Docker ports) |
| Docker page works but shows the old model | Rebuild: `docker compose up --build -d` |
| Port 8000 / 8080 already in use | `docker compose down`, or stop the local `uvicorn` before starting Docker (and vice versa) |

---

## 6. What is not in Git (regenerated by the steps above)

| Lost on a fresh clone | Restored by |
|---|---|
| `.venv\` | step 1.3 |
| `frontend\node_modules\` | step 1.4 |
| `data\raw\` | step 1.5 |
| `ml\models\absa-distilbert\` | step 1.6 |
| `ml\mlflow.db`, `mlruns\` (run history) | step 1.6 creates a new one; past run history is not recoverable |
