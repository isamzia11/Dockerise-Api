# Transformer Text Processing API – FastAPI + Docker + GitHub Actions

[![CI](https://github.com/isamzia11/Dockerise-Api/actions/workflows/ci.yml/badge.svg)](https://github.com/isamzia11/Dockerise-Api/actions/workflows/ci.yml)
[![Docker Build](https://github.com/isamzia11/Dockerise-Api/actions/workflows/docker.yml/badge.svg)](https://github.com/isamzia11/Dockerise-Api/actions/workflows/docker.yml)

A beginner-friendly REST API that uses a **real pretrained Transformer**
(`sentence-transformers/all-MiniLM-L6-v2`) to tokenize text and turn it into
384-dimensional sentence embeddings. The project also shows a complete
DevOps workflow: automated tests, Docker, Docker Compose, and a GitHub Actions
CI/CD pipeline that publishes the image to GitHub Container Registry (GHCR).

---

## Table of contents

1. [Project objectives](#1-project-objectives)
2. [Technology stack](#2-technology-stack)
3. [Project architecture](#3-project-architecture)
4. [Transformer concepts explained](#4-transformer-concepts-explained)
5. [API endpoints and examples](#5-api-endpoints-and-examples)
6. [Installation](#6-installation)
7. [Local development](#7-local-development)
8. [Testing](#8-testing)
9. [Docker](#9-docker)
10. [Docker Compose](#10-docker-compose)
11. [GitHub Actions (CI/CD)](#11-github-actions-cicd)
12. [Publishing to GHCR](#12-publishing-to-ghcr)
13. [Git workflow and branch protection](#13-git-workflow-and-branch-protection)
14. [Troubleshooting](#14-troubleshooting)
15. [Future improvements](#15-future-improvements)

---

## 1. Project objectives

- Understand and demonstrate basic Transformer concepts.
- Build a FastAPI application with validated requests (Pydantic).
- Tokenize text with a pretrained Hugging Face tokenizer (`AutoTokenizer`).
- Create sentence embeddings with a pretrained Transformer model (`AutoModel`).
- Test everything automatically with Pytest.
- Package the app with Docker and Docker Compose.
- Automate testing, Docker builds and image publishing with GitHub Actions.

## 2. Technology stack

| Purpose | Tool |
|---|---|
| Language | Python 3.11 |
| Web framework / server | FastAPI, Uvicorn |
| Validation | Pydantic |
| NLP | Hugging Face Transformers, Tokenizers, PyTorch (CPU) |
| Testing | Pytest, HTTPX (via FastAPI `TestClient`) |
| Code quality | Black (formatting), Ruff (linting) |
| Containers | Docker, Docker Compose |
| CI/CD | Git, GitHub, GitHub Actions, GHCR |

## 3. Project architecture

```text
Dockerise-Api/                    (the repository root)
├── app/
│   ├── main.py                   # FastAPI app, endpoints, error handlers
│   ├── config.py                 # settings (model name, limits, ...)
│   ├── models/
│   │   └── schemas.py            # Pydantic request / response models
│   └── services/
│       └── transformer_service.py# loads the model; tokenize / embed / process
├── tests/
│   ├── conftest.py               # fake service + test client fixture
│   ├── test_health.py
│   ├── test_tokenize.py
│   ├── test_embed.py
│   ├── test_process.py
│   └── test_integration.py       # uses the real pretrained model
├── .github/workflows/
│   ├── ci.yml                    # lint + tests
│   ├── docker.yml                # build image + smoke test
│   └── release.yml               # publish image to GHCR on version tags
├── Dockerfile
├── docker-compose.yml
├── .dockerignore / .gitignore
├── requirements.txt              # runtime dependencies
├── requirements-dev.txt          # + pytest, httpx, black, ruff
├── pyproject.toml                # Black / Ruff / Pytest settings
└── README.md / LICENSE
```

> The project lives at the repository root (rather than in a
> `transformer-fastapi/` sub-folder) because GitHub only runs workflows from
> `.github/workflows` at the root of a repository.

### How a request flows through the app

```mermaid
flowchart LR
    Client["Client<br/>(curl, browser, /docs)"] -->|"POST /embed<br/>{ text }"| API["main.py<br/>FastAPI endpoint"]
    API --> Validate["schemas.py<br/>Pydantic validation"]
    Validate -->|invalid| Err["HTTP 422<br/>clear error message"]
    Validate -->|valid| Service["transformer_service.py<br/>TransformerService"]
    Service --> Tok["AutoTokenizer<br/>text → token IDs"]
    Tok --> Model["AutoModel (MiniLM)<br/>token IDs → token vectors"]
    Model --> Pool["Mean pooling + normalize<br/>→ 384-number vector"]
    Pool --> API
    API -->|JSON| Client
```

**Responsibilities**

- **`config.py`** – all settings in one place; each can be overridden by an
  environment variable (that is how Docker passes settings in).
- **`schemas.py`** – describes what valid input and output look like.
- **`transformer_service.py`** – the only file that talks to Hugging Face.
  The model is loaded **once** and reused for every request.
- **`main.py`** – creates the app, loads the model at startup, defines the
  endpoints and turns errors into friendly HTTP responses.

## 4. Transformer concepts explained

### Tokenizer

A neural network cannot read letters; it needs numbers. The **tokenizer**
splits text into pieces called *tokens* and looks each one up in a fixed
vocabulary (about 30,000 entries for MiniLM) to get its **token ID**.

MiniLM uses **WordPiece subword tokenization**. Common words are a single
token, while rare words are split into smaller known pieces. A piece that
continues a word starts with `##`. Real output from this API:

```text
"Tokenization handles unbelievably rare words like electroencephalography"

["token", "##ization", "handles", "un", "##bel", "##ie", "##va", "##bly",
 "rare", "words", "like", "electro", "##ence", "##pha", "##log", "##raphy"]
```

This is why the tokenizer can handle *any* word, even ones it has never seen,
and why `token_count` is often larger than the number of words. (Python's
`split()` would just cut on spaces, which is **not** what a Transformer uses.)

The model also adds two special tokens: `[CLS]` at the start and `[SEP]` at
the end. `/tokenize` hides them so you only see tokens from your text, but
they are included when the embedding is calculated.

### Embeddings

Inside the model, every token ID is looked up in an **embedding table** that
turns it into a vector of 384 numbers. Words with similar meanings end up with
similar vectors. These vectors are what the rest of the network works on.

### Attention (self-attention)

In a sentence, the meaning of a word depends on the other words
(“bank” in *river bank* vs. *bank account*). **Self-attention** lets every
token look at every other token and decide how much each one matters to it.
Each token's vector is then updated with information from the tokens it pays
attention to.

### Multi-head attention

Instead of one attention calculation, the model runs several in parallel,
called **heads** (MiniLM has 12 per layer). Each head can learn a different
kind of relationship – for example one head may link verbs to their subjects,
another may link pronouns to the nouns they refer to. The results of all
heads are combined.

### Positional encoding

Attention by itself does not know the order of tokens – “dog bites man” and
“man bites dog” would look the same. So a **position embedding** (a vector
that represents position 0, 1, 2, …) is added to each token embedding. This
gives the model information about word order.

### Transformer encoder

`all-MiniLM-L6-v2` is an **encoder-only** Transformer (a small, distilled
BERT-style model) with **6 layers**. Each layer contains multi-head
self-attention followed by a small feed-forward network. Encoders read the
whole sentence at once and are designed to *understand* text (not to
generate it).

### Sentence embedding

After the 6 layers we have one 384-number vector **per token**. To get a
single vector for the whole sentence, this API uses **mean pooling** – it
averages the token vectors (ignoring padding) – and then **normalizes** the
result to length 1. That gives a fixed-size **384-dimensional sentence
embedding**, no matter how long the text is. Similar sentences produce
vectors that point in similar directions, which is useful for semantic
search, clustering and similarity.

> Inputs longer than **256 tokens** are truncated before the model sees them,
> because that is the maximum length the model was trained on.

## 5. API endpoints and examples

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Check the API is running |
| GET | `/health` | Health information and model status |
| POST | `/tokenize` | Text → tokens and token IDs |
| POST | `/embed` | Text → 384-dimensional embedding |
| POST | `/process` | Tokenization + embedding together |

Interactive documentation: <http://127.0.0.1:8000/docs>

All responses below were produced by the running API (embedding lists are
shortened here – the real response contains all 384 numbers).

### `GET /`

```bash
curl http://localhost:8000/
```

```json
{"message": "Transformer Text Processing API is running", "status": "healthy"}
```

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{"status": "healthy", "model": "sentence-transformers/all-MiniLM-L6-v2", "model_loaded": true}
```

`model_loaded` is `false` while the model is still loading, or if it could not
be loaded.

### `POST /tokenize`

```bash
curl -X POST http://localhost:8000/tokenize \
  -H "Content-Type: application/json" \
  -d '{"text": "Transformers are powerful deep learning models"}'
```

```json
{
  "original_text": "Transformers are powerful deep learning models",
  "tokens": ["transformers", "are", "powerful", "deep", "learning", "models"],
  "token_ids": [19081, 2024, 3928, 2784, 4083, 4275],
  "token_count": 6
}
```

### `POST /embed`

```bash
curl -X POST http://localhost:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"text": "Artificial intelligence is transforming healthcare"}'
```

```json
{
  "text": "Artificial intelligence is transforming healthcare",
  "embedding_dimension": 384,
  "embedding": [0.03487, 0.04129, 0.04956, "... 381 more numbers"]
}
```

### `POST /process`

```bash
curl -X POST http://localhost:8000/process \
  -H "Content-Type: application/json" \
  -d '{"text": "Transformers use attention mechanisms"}'
```

```json
{
  "original_text": "Transformers use attention mechanisms",
  "tokens": ["transformers", "use", "attention", "mechanisms"],
  "token_ids": ["..."],
  "token_count": 4,
  "embedding_dimension": 384,
  "embedding": ["... 384 numbers"]
}
```

### Validation and errors

Rules for `text`: must be a string, 1–2,000 characters, and not only
whitespace.

```bash
curl -X POST http://localhost:8000/tokenize \
  -H "Content-Type: application/json" -d '{"text": "   "}'
```

```json
{"detail": "Invalid request", "errors": [{"field": "text", "message": "Text must not be empty or contain only whitespace."}]}
```

| Situation | Status code |
|---|---|
| Success | `200` |
| Empty / whitespace / too long / not a string / missing field / broken JSON | `422` |
| Wrong HTTP method (e.g. `GET /tokenize`) | `405` |
| Model could not be loaded | `503` |
| Unexpected internal error (details are logged, never returned) | `500` |

## 6. Installation

Requirements: **Python 3.11** and Git. Docker is only needed for sections 9–10.

```bash
git clone https://github.com/isamzia11/Dockerise-Api.git
cd Dockerise-Api

python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements-dev.txt   # runtime + test/lint tools
```

`requirements.txt` holds only what the API needs to run; `requirements-dev.txt`
adds `pytest`, `httpx`, `black` and `ruff`. Versions are pinned so everyone
gets the same, tested combination.

> **Linux tip:** add `--extra-index-url https://download.pytorch.org/whl/cpu`
> to install the much smaller CPU-only PyTorch build (the Dockerfile and CI
> do this).

### First model download

On the first start the model (~90 MB) is downloaded from the Hugging Face Hub
into a cache folder (`~/.cache/huggingface` by default, or `$HF_HOME`). Later
starts reuse the cached files and are much faster.

## 7. Local development

```bash
uvicorn app.main:app --reload
```

- API: <http://127.0.0.1:8000>
- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>

Settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face model |
| `MAX_TEXT_LENGTH` | `2000` | Max characters per request |
| `LOAD_MODEL_ON_STARTUP` | `true` | Load model when the server starts |
| `HF_HOME` | `~/.cache/huggingface` | Model cache folder |

Format and lint before committing:

```bash
black .
ruff check .
```

## 8. Testing

```bash
pytest -v                       # all tests
pytest -v -m "not integration"  # fast tests only (no model download)
pytest -v -m integration        # only the real-model tests
```

How the tests are organised:

- **Endpoint tests** (`test_health`, `test_tokenize`, `test_embed`,
  `test_process`) replace the real model with `FakeTransformerService`
  (see `tests/conftest.py`) using FastAPI's `app.dependency_overrides`. They
  are fast, deterministic and need no internet.
- They cover: root and health endpoints, valid requests, empty, whitespace,
  oversized, non-string and missing text, broken JSON, wrong method, embedding
  dimension, 503 when the model is unavailable, and 500 errors that hide
  internal details.
- **Integration tests** (`test_integration.py`) load the **real** model once
  and check real tokens, subwords, the 384 dimensions, unit length,
  determinism, and that similar sentences get more similar embeddings. If the
  model cannot be downloaded they are **skipped**, not failed.

## 9. Docker

```bash
docker build -t transformer-fastapi .
docker run -p 8000:8000 transformer-fastapi
```

Test it (wait until the model has downloaded – watch the logs):

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/tokenize -H "Content-Type: application/json" -d '{"text": "Hello Docker"}'
curl -X POST http://localhost:8000/embed -H "Content-Type: application/json" -d '{"text": "Hello Docker"}'
curl -X POST http://localhost:8000/process -H "Content-Type: application/json" -d '{"text": "Hello Docker"}'
```

What the Dockerfile does:

- Uses the official `python:3.11-slim` base image.
- Copies `requirements.txt` **before** the code so the slow dependency layer
  is cached and only rebuilt when requirements change.
- Installs the **CPU-only** PyTorch build (no GPU libraries needed).
- Runs as a **non-root user** (`appuser`).
- Has a `HEALTHCHECK` that calls `/health` (with a 3-minute start period for
  the first model download).
- `.dockerignore` keeps `venv`, `.git`, `tests`, caches and `.env` out of the
  image.

> **Image size:** PyTorch and Transformers are large libraries, so the image
> is still about 1.7–1.9 GB even with the CPU-only build. This is the normal
> cost of running a real deep-learning model.

To keep the model between `docker run`s, mount a volume:

```bash
docker run -p 8000:8000 -v hf_model_cache:/app/hf_cache transformer-fastapi
```

## 10. Docker Compose

```bash
docker compose up --build      # build and start (add -d to run in background)
docker compose ps              # shows "healthy" once the model is loaded
docker compose logs -f api     # follow logs
docker compose down            # stop (the model cache volume is kept)
docker compose down -v         # stop and delete the model cache volume
```

`docker-compose.yml` defines one `api` service with port `8000`, environment
variables, a health check, and a **named volume** `hf_model_cache` so the
model is downloaded only once, even after the container is recreated.

## 11. GitHub Actions (CI/CD)

```mermaid
flowchart LR
    Code["💻 Code<br/>(feature branch)"] -->|git push| GitHub["GitHub<br/>repository"]
    GitHub -->|push / pull request| Actions["GitHub Actions"]
    Actions --> CI["ci.yml<br/>compile · Black · Ruff · Pytest"]
    Actions --> Docker["docker.yml<br/>build image · smoke test"]
    CI -->|all green| Merge["Merge PR<br/>into main"]
    Docker -->|all green| Merge
    Merge -->|"git tag v1.0.0"| Release["release.yml<br/>build & push"]
    Release --> GHCR["📦 GHCR<br/>ghcr.io/owner/transformer-fastapi"]
```

| Workflow | Runs on | What it does |
|---|---|---|
| `ci.yml` | push to `main`, PRs to `main` | Python 3.11 setup, pip cache, install deps, `compileall`, Black check, Ruff, Pytest (incl. real-model tests, model cached between runs), uploads JUnit test results |
| `docker.yml` | push to `main`, PRs to `main` | Buildx build (with GitHub Actions cache), starts the container, waits for `/health`, calls the POST endpoints, checks it runs as non-root. **Never pushes**, so it is safe for pull requests. |
| `release.yml` | pushing a tag `v*.*.*` | Logs in to GHCR with `GITHUB_TOKEN`, builds the image for `linux/amd64` and `linux/arm64` (Intel PCs and Apple Silicon Macs) and pushes it tagged `vX.Y.Z`, `X.Y.Z` and `latest` |

Any failing step (tests, formatting, linting, build, smoke test) makes the
workflow fail and shows a red ❌ on the commit / pull request.

## 12. Publishing to GHCR

1. Make sure `main` is green, then create and push a version tag:

   ```bash
   git checkout main
   git pull
   git tag v1.0.0
   git push origin v1.0.0
   ```

2. The **Release** workflow builds and pushes:

   ```text
   ghcr.io/<owner>/transformer-fastapi:v1.0.0
   ghcr.io/<owner>/transformer-fastapi:1.0.0
   ghcr.io/<owner>/transformer-fastapi:latest
   ```

   The owner is taken from `github.repository_owner`, so nothing is hardcoded.

3. Pull and run it anywhere:

   ```bash
   docker pull ghcr.io/<owner>/transformer-fastapi:latest
   docker run -p 8000:8000 ghcr.io/<owner>/transformer-fastapi:latest
   ```

**Package settings:** new GHCR packages are **private** by default. To let
anyone pull without logging in, open your GitHub profile → **Packages** →
`transformer-fastapi` → **Package settings** → **Change visibility** →
*Public*. For a private package, log in first:
`echo <PAT> | docker login ghcr.io -u <username> --password-stdin` (a personal
access token with `read:packages`). If the push fails with
`permission_denied`, check *Settings → Actions → General → Workflow
permissions* in the repository, and in *Package settings → Manage Actions
access* make sure this repository has **Write** access.

## 13. Git workflow and branch protection

```bash
git checkout -b feature/my-change
# ... edit, test ...
git add .
git commit -m "feat: describe the change"
git push -u origin feature/my-change
# open a pull request into main; merge once CI and Docker Build are green
```

Commit messages follow the *Conventional Commits* style (`feat:`, `fix:`,
`test:`, `build:`, `ci:`, `docs:`, `chore:`).

**Branch protection is not configured automatically.** Set it up once in
GitHub: *Settings → Branches → Add branch ruleset* (or *Add rule*) for `main`:

- ✅ Require a pull request before merging
- ✅ Require status checks to pass: **Lint and test** (CI) and
  **Build and smoke test** (Docker Build)
- ✅ Block force pushes

(The checks only appear in the list after the workflows have run at least
once.)

## 14. Troubleshooting

| Problem | Solution |
|---|---|
| `address already in use` on port 8000 | Another program uses the port. Run on another port: `uvicorn app.main:app --port 8001` or `docker run -p 8001:8000 ...` |
| First start is slow | The model is being downloaded (~90 MB). Later starts use the cache. |
| `/tokenize` returns 503 | The model could not be loaded – check internet access and the logs, then restart. |
| Container shows `unhealthy` | Check `docker logs <container>`; the model may still be downloading or the download failed. |
| `pip install torch` is very large on Linux | Use the CPU index: `--extra-index-url https://download.pytorch.org/whl/cpu`. |
| Integration tests are skipped | The model could not be downloaded (offline). Fast tests still run. |
| CI fails on Black / Ruff | Run `black .` and `ruff check . --fix` locally, then commit. |
| GHCR push denied | See the package permission notes in section 12. |
| `no matching manifest for linux/arm64` when pulling | That image version was built for amd64 only. Pull with `--platform linux/amd64` (runs under emulation) or use a version released with the multi-platform workflow. |
| `failed to connect to the docker API ... docker.sock` | Docker Desktop is not running. Start it with `open -a Docker` and wait for "Engine running". |

## 15. Future improvements

- A `/similarity` endpoint that compares two texts with cosine similarity.
- Batch endpoints that process several texts in one request.
- Pre-download the model during `docker build` for fully offline containers.
- Request logging / metrics and simple rate limiting.

## License

[MIT](LICENSE)
