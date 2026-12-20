## 1. Project Overview

Act as a senior Python backend engineer, Machine Learning engineer, and DevOps engineer.

Build a complete, production-style but beginner-friendly project titled:

**Transformer Text Processing API – FastAPI + Docker + GitHub Actions**

The objective is to develop a REST API using FastAPI that demonstrates fundamental Transformer NLP concepts, exposes text-processing endpoints, runs automated tests, builds a Docker image, and implements a complete GitHub Actions CI/CD pipeline.

The project must be developed from beginning to end, with every stage documented and tested.

### Main objectives

1. Understand and demonstrate basic Transformer concepts.
2. Build a FastAPI application.
3. Implement text preprocessing and tokenization.
4. Use a pretrained Transformer tokenizer.
5. Generate text embeddings using a pretrained Transformer model.
6. Expose functionality through REST API endpoints.
7. Validate API requests using Pydantic.
8. Write automated tests using Pytest.
9. Containerize the application using Docker.
10. Automate testing and Docker builds using GitHub Actions.
11. Publish the Docker image to GitHub Container Registry (GHCR).
12. Document how to run and test the complete application.

## 2. Technology Stack

Use only the following technologies:

- Python 3.11
- FastAPI
- Uvicorn
- Pydantic
- Hugging Face Transformers
- Hugging Face Tokenizers
- PyTorch
- Pytest
- HTTPX
- Docker
- Docker Compose
- Git and GitHub
- GitHub Actions
- GitHub Container Registry (GHCR)

Avoid unnecessary frameworks and libraries.

Do not use Kubernetes, microservices, Celery, Redis, databases, or complicated cloud infrastructure.

The objective is to demonstrate a complete backend and DevOps workflow without making the project unnecessarily complicated.

## 3. Application Functionality

Build an API that accepts text and performs basic Transformer-related operations.

Use a lightweight pretrained model:

`sentence-transformers/all-MiniLM-L6-v2`

Use the Hugging Face ecosystem to load the model and tokenizer.

The application must support the following endpoints.

### Endpoint 1: Health Check

Route:

`GET /`

Purpose:

Check whether the API is running.

Example response:

```json
{
  "message": "Transformer Text Processing API is running",
  "status": "healthy"
}
```

### Endpoint 2: API Health

Route:

`GET /health`

Purpose:

Return application health information.

Example response:

```json
{
  "status": "healthy",
  "model": "sentence-transformers/all-MiniLM-L6-v2"
}
```

### Endpoint 3: Tokenization

Route:

`POST /tokenize`

Purpose:

Accept text and convert it into tokens using the actual pretrained Transformer tokenizer.

Input:

```json
{
  "text": "Transformers are powerful deep learning models"
}
```

Output:

```json
{
  "original_text": "Transformers are powerful deep learning models",
  "tokens": [
    "transformers",
    "are",
    "powerful",
    "deep",
    "learning",
    "models"
  ],
  "token_ids": [ ... ],
  "token_count": 6
}
```

Important:
- Use the Hugging Face AutoTokenizer.
- Do not use Python's split() as the actual Transformer tokenizer.
- Return actual tokenizer output.
- Explain subword tokenization in the documentation.

### Endpoint 4: Text Embedding

Route:

`POST /embed`

Purpose:

Convert input text into a numerical embedding using the pretrained Transformer model.

Input:

```json
{
  "text": "Artificial intelligence is transforming healthcare"
}
```

Output:

```json
{
  "text": "Artificial intelligence is transforming healthcare",
  "embedding_dimension": 384,
  "embedding": [0.012, -0.023, 0.045]
}
```

Important:
- Use the pretrained Sentence Transformer model.
- Generate a 384-dimensional embedding.
- Convert tensors into ordinary Python lists before returning JSON.
- Use inference mode.
- Do not implement neural network training.
- Keep the implementation simple.

### Endpoint 5: Text Processing

Route:

`POST /process`

Purpose:

Combine tokenization and embedding into one endpoint.

Input:

```json
{
  "text": "Transformers use attention mechanisms"
}
```

Output:

```json
{
  "original_text": "Transformers use attention mechanisms",
  "tokens": [],
  "token_count": 5,
  "embedding_dimension": 384,
  "embedding": []
}
```

Return actual results rather than placeholder values.

## 4. Input Validation

Use Pydantic models.

Requirements:

- Text must be a string.
- Text must not be empty.
- Reject whitespace-only input.
- Set a reasonable maximum input length, such as 2,000 characters.
- Return appropriate HTTP status codes.
- Return clear validation error messages.

Handle errors gracefully.

Do not expose unnecessary internal Python exceptions to API users.

## 5. Project Architecture

Use a clean but simple modular architecture.

Create this structure:

```text
transformer-fastapi/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py
│   │
│   └── services/
│       ├── __init__.py
│       └── transformer_service.py
│
├── tests/
│   ├── __init__.py
│   ├── test_health.py
│   ├── test_tokenize.py
│   ├── test_embed.py
│   └── test_process.py
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── docker.yml
│       └── release.yml
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── LICENSE
```

### Architecture responsibilities

**main.py**
- Initialize FastAPI.
- Register API endpoints.
- Connect endpoints to the service layer.
- Configure API metadata.

**config.py**
- Store model name.
- Store application settings.
- Keep configuration separate from application logic.

**schemas.py**
- Define Pydantic request and response models.
- Validate incoming data.

**transformer_service.py**
- Load pretrained tokenizer and model.
- Implement tokenization.
- Implement embedding generation.
- Implement combined text processing.

Keep the architecture understandable.

Do not introduce unnecessary design patterns or complicated abstractions.

## 6. Transformer Implementation Requirements

Explain and implement the following concepts in the project documentation:

### Tokenizer

Explain how the tokenizer converts input text into token IDs.

### Embeddings

Explain how token IDs are converted into numerical vector representations.

### Attention

Explain that the Transformer uses self-attention to understand relationships between tokens.

### Multi-Head Attention

Explain how multiple attention heads learn different relationships between tokens.

### Positional Encoding

Explain how positional information helps Transformer models understand token order.

### Transformer Encoder

Explain that the selected MiniLM model uses a Transformer encoder architecture.

### Sentence Embedding

Explain how the model generates a fixed-size 384-dimensional representation of the input sentence.

The API does not need to expose the internal attention matrices or train a Transformer.

The objective is to use an actual pretrained Transformer and expose its functionality through an API.

## 7. Development Pipeline

Develop the project in the following stages.

Do not skip stages.

Every stage must have working code, testing, Git commits, and documentation updates.

### Stage 1: Project Initialization

Tasks:

1. Create the project directory.
2. Initialize Git.
3. Create the directory structure.
4. Create a Python virtual environment.
5. Install initial dependencies.
6. Create `.gitignore`.
7. Create the initial README.

Commands:

```bash
mkdir transformer-fastapi
cd transformer-fastapi

git init -b main

python3 -m venv venv

source venv/bin/activate
```

Create the initial files.

Git commit:

```bash
git add .
git commit -m "chore: initialize project structure"
```

### Stage 2: FastAPI Development

Tasks:

1. Create the FastAPI application.
2. Configure application metadata.
3. Implement the root endpoint.
4. Implement the health endpoint.
5. Implement Pydantic schemas.
6. Implement tokenizer service.
7. Implement embedding service.
8. Implement combined processing endpoint.
9. Add proper error handling.

Test the API locally:

```bash
uvicorn app.main:app --reload
```

Documentation:

```text
http://127.0.0.1:8000/docs
```

Git commit:

```bash
git add .
git commit -m "feat: implement transformer FastAPI endpoints"
```

### Stage 3: Automated Testing

Use Pytest and FastAPI TestClient or HTTPX.

Write tests for:

- Root endpoint.
- Health endpoint.
- Valid tokenization request.
- Empty text validation.
- Oversized text validation.
- Valid embedding generation.
- Embedding dimension.
- Combined processing endpoint.
- Invalid requests.

Important:

- Avoid downloading the pretrained model repeatedly during every test.
- Use dependency injection or a simple mocked Transformer service for most endpoint tests.
- Add at least one integration test that uses the real pretrained model when model availability permits.
- Make tests deterministic.
- Ensure test failures are meaningful.

Run:

```bash
pytest -v
```

Git commit:

```bash
git add .
git commit -m "test: add API and transformer service tests"
```

### Stage 4: Dockerization

Create a Dockerfile.

Requirements:

1. Use an official Python 3.11 slim base image.
2. Set the working directory.
3. Install Python dependencies.
4. Copy application files.
5. Expose port 8000.
6. Start the FastAPI application using Uvicorn.
7. Run the container as a non-root user.
8. Use appropriate Docker image caching practices.
9. Avoid copying virtual environments or Git history into the image.

Example Dockerfile structure:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Improve this example as necessary to satisfy all security and operational requirements.

Create `.dockerignore` containing:

- venv
- __pycache__
- .git
- .pytest_cache
- .env
- tests

Build image:

```bash
docker build -t transformer-fastapi .
```

Run container:

```bash
docker run -p 8000:8000 transformer-fastapi
```

Test:

```bash
curl http://localhost:8000/health
```

Also test the POST endpoints.

Git commit:

```bash
git add .
git commit -m "build: dockerize FastAPI application"
```

### Stage 5: Docker Compose

Create `docker-compose.yml`.

Requirements:

- Define one API service.
- Build the image from the Dockerfile.
- Map port 8000.
- Configure environment variables.
- Add a health check.
- Use a named volume for the Hugging Face model cache so the model does not need to be downloaded every time the container restarts.

Run:

```bash
docker compose up --build
```

Stop:

```bash
docker compose down
```

Git commit:

```bash
git add .
git commit -m "build: add Docker Compose configuration"
```

## 8. GitHub Actions CI/CD Pipeline

This is a major requirement.

Implement GitHub Actions for automated quality checks, tests, Docker builds, and image publishing.

Create all workflows under:

`.github/workflows/`

### Workflow 1: Continuous Integration

File:

`ci.yml`

Trigger:

- Push to main.
- Pull requests targeting main.

Pipeline:

1. Checkout repository.
2. Set up Python 3.11.
3. Cache pip dependencies.
4. Install requirements.
5. Install development dependencies.
6. Run Python compilation checks.
7. Run formatting checks using Black.
8. Run linting using Ruff.
9. Run Pytest.
10. Upload test results if useful.

The pipeline must fail when tests, formatting checks, or linting fail.

Keep the workflow readable.

### Workflow 2: Docker Build and Validation

File:

`docker.yml`

Trigger:

- Push to main.
- Pull requests targeting main.

Pipeline:

1. Checkout repository.
2. Set up Docker Buildx.
3. Build the Docker image.
4. Validate that the image builds successfully.
5. Optionally perform a container smoke test.
6. Verify the health endpoint.

Do not publish Docker images from untrusted pull requests.

### Workflow 3: Docker Image Publishing

File:

`release.yml`

Trigger:

- Push a version tag such as `v1.0.0`.

Pipeline:

1. Checkout repository.
2. Set up Docker Buildx.
3. Authenticate with GitHub Container Registry.
4. Build the Docker image.
5. Tag the image.
6. Push the image to GHCR.

Use:

`${{ secrets.GITHUB_TOKEN }}`

Configure permissions:

```yaml
permissions:
  contents: read
  packages: write
```

Image naming:

```text
ghcr.io/USERNAME/transformer-fastapi:latest
ghcr.io/USERNAME/transformer-fastapi:v1.0.0
```

Use GitHub repository metadata where possible instead of hardcoding usernames.

Use Docker Build Push Action and GitHub Actions cache.

Document any required repository package visibility settings.

## 9. GitHub Repository Workflow

The project must follow a professional Git workflow.

Use:

- `main` as the default branch.
- Feature branches for development.
- Pull requests for merging.
- GitHub Actions checks before merging.

Example:

```bash
git checkout -b feature/fastapi-endpoints
```

After implementation:

```bash
git add .
git commit -m "feat: add text processing endpoints"

git push -u origin feature/fastapi-endpoints
```

Create a pull request into main.

Configure GitHub branch protection:

- Require pull requests.
- Require CI checks to pass.
- Require Docker build checks to pass.
- Prevent force pushes to main.

Do not claim branch protection is configured automatically unless it has actually been configured through GitHub settings or an authorized API.

## 10. Requirements Management

Create:

`requirements.txt`

Include only runtime dependencies.

Create:

`requirements-dev.txt`

Include development dependencies such as:

- pytest
- httpx
- black
- ruff

Pin compatible dependency versions and ensure the selected PyTorch and Transformers versions work with Python 3.11.

Avoid unnecessary dependencies.

Document installation commands.

## 11. README Documentation

Create a comprehensive README.md.

Include:

1. Project title.
2. Project description.
3. Project objectives.
4. Technology stack.
5. Project architecture.
6. Transformer concepts explained.
7. API endpoints and examples.
8. Installation instructions.
9. Local development instructions.
10. Testing instructions.
11. Docker build instructions.
12. Docker Compose instructions.
13. GitHub Actions explanation.
14. GHCR publishing instructions.
15. Example API requests and responses.
16. Troubleshooting.
17. Future improvements.

Include architecture diagrams using Mermaid.

Include a CI/CD pipeline diagram showing:

Code → GitHub → GitHub Actions → Tests → Docker Build → GHCR.

Keep explanations beginner-friendly.

## 12. Code Quality Rules

These requirements are mandatory.

1. Write simple Python code.
2. Use descriptive variable names.
3. Avoid one-liners that make code difficult to understand.
4. Avoid unnecessary decorators and abstractions.
5. Avoid advanced Python metaprogramming.
6. Avoid overly complicated inheritance.
7. Write small functions with clear responsibilities.
8. Add comments where the logic may be difficult for beginners.
9. Follow PEP 8.
10. Use meaningful function and class names.
11. Handle errors properly.
12. Do not duplicate code.
13. Do not use placeholder responses for actual model operations.
14. Do not write everything in one Python file.

Every function should be easy to explain to a university instructor.

## 13. Resource and Performance Considerations

The selected pretrained model requires downloading model weights.

Implement the following:

- Load the model once during application startup or through a cached service.
- Do not reload the model for every request.
- Use inference mode.
- Cache the downloaded model files.
- Use CPU by default for portability.
- Do not require a GPU.
- Document the initial model download.
- Configure a persistent Docker cache volume.
- Handle model loading errors clearly.

Be aware that PyTorch and Transformer dependencies increase Docker image size.

Do not attempt to artificially hide this cost.

## 14. GitHub Actions at Every Development Stage

For every major stage:

1. Implement the code.
2. Run relevant local checks.
3. Add or update automated tests.
4. Update documentation.
5. Commit changes.
6. Push to GitHub.
7. Verify the relevant GitHub Actions workflow.

Use the CI pipeline throughout development instead of waiting until the end.

The final CI pipeline should validate the entire application.

Do not create fake GitHub Action execution results.

If GitHub authentication is unavailable, generate the complete workflow files and provide commands for the user to run them.

## 15. Final Deliverables

At completion, the project must contain:

- Fully working FastAPI application.
- Actual Hugging Face tokenizer.
- Actual pretrained Transformer embeddings.
- Five API endpoints.
- Pydantic validation.
- Modular source code.
- Automated Pytest suite.
- Dockerfile.
- Docker Compose configuration.
- Docker health check.
- Three GitHub Actions workflows.
- GHCR publishing configuration.
- `.gitignore`.
- `.dockerignore`.
- Complete README.
- Mermaid architecture diagram.
- CI/CD pipeline diagram.
- Example API requests and responses.

## 16. Final Verification Checklist

Before declaring the project complete, verify each requirement.

### Application

- [ ] FastAPI starts successfully.
- [ ] Root endpoint works.
- [ ] Health endpoint works.
- [ ] Tokenization endpoint works.
- [ ] Embedding endpoint works.
- [ ] Processing endpoint works.
- [ ] Input validation works.
- [ ] API documentation works.

### Testing

- [ ] Pytest executes successfully.
- [ ] API tests pass.
- [ ] Validation tests pass.
- [ ] Embedding dimensions are correct.
- [ ] Integration test works when model dependencies are available.

### Docker

- [ ] Docker image builds successfully.
- [ ] Container starts successfully.
- [ ] Health check passes.
- [ ] API is accessible through port 8000.
- [ ] Docker Compose works.

### GitHub Actions

- [ ] CI workflow runs.
- [ ] Formatting checks run.
- [ ] Linting checks run.
- [ ] Tests run automatically.
- [ ] Docker build workflow runs.
- [ ] Release workflow is configured.
- [ ] GHCR publishing works after version tagging.

### Documentation

- [ ] README is complete.
- [ ] API examples are accurate.
- [ ] Docker instructions work.
- [ ] CI/CD architecture is documented.

## 17. How You Must Work

Follow these instructions throughout implementation.

**Do not just provide an explanation or sample snippets. Build the actual project files.**

Work in the following manner:

1. Inspect the current working directory before creating files.
2. If it is empty, initialize the project.
3. If an existing project is present, inspect it and preserve relevant files.
4. Implement the complete project stage by stage.
5. Create all source files and configuration files.
6. Execute commands where the environment permits.
7. Run tests after implementation.
8. Build and test the Docker image if Docker is available.
9. Validate GitHub Actions YAML files.
10. Fix errors rather than merely reporting them.
11. Maintain a simple implementation.
12. Update README as development progresses.
13. Use meaningful Git commits.
14. Never claim a command, test, deployment, or workflow succeeded unless it was actually executed and verified.

At the end, provide:

- Final project directory structure.
- Explanation of each important file.
- Commands to run the application locally.
- Commands to build and run Docker.
- Instructions to push the repository to GitHub.
- Instructions to configure GitHub Actions.
- Instructions to publish the Docker image to GHCR.
- Test execution summary.
- Remaining manual steps, if any.

**Most important:** The project must be simple enough that a beginner Python student can understand, modify, run, and explain every major component during a university practical demonstration.