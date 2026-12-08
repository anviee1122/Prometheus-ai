![Prometheus Nexus](assets/banner.png)

# Prometheus Nexus V11.0

**Discover. Reason. Validate. Innovate.**

An AI-powered scientific discovery and neuro-symbolic reasoning platform for engineering students, researchers and educators. Prometheus Nexus integrates 32 research and computational modules in an animated local research workspace.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688) ![Release](https://img.shields.io/badge/Release-V11.0-6366f1) ![Status](https://img.shields.io/badge/Status-Research%20prototype-orange)

## Overview

Scientific research often requires switching between literature databases, mathematical tools, statistical software and AI assistants. Prometheus Nexus brings these workflows together, combining LLM-assisted research with formal logic and numerical computation. It is a research prototype, not an autonomous scientist or a substitute for expert review.

## Features

- Animated Nexus dashboard with SVG orbital visualization, theme switching, searchable navigation and Ctrl+K command palette.
- Literature retrieval from OpenAlex and lexical retrieval from uploaded text PDFs.
- Sequential AI-assisted research, hypothesis generation, critique and reporting.
- Propositional entailment and counterexamples using Z3; symbolic mathematics using SymPy.
- Local scientific computing, statistical analysis, machine learning and graph analytics.
- Research history in SQLite; Markdown, JSON and numerical CSV exports.
- Numbered citation auditing, request-size checks, trusted-host and local-origin restrictions.

## Architecture

```mermaid
flowchart TD
    UI[Animated Nexus dashboard] --> API[FastAPI backend]
    API --> R[Research workflows]
    API --> L[Formal reasoning and mathematics]
    API --> C[Computational laboratories]
    R --> G[Groq LLM]
    R --> O[OpenAlex]
    R --> P[Lexical PDF retrieval]
    P --> D[(SQLite)]
    API --> D
    L --> Z[Z3 and SymPy]
    C --> S[NumPy, SciPy, scikit-learn, statsmodels, NetworkX]
```

## Research modules

| Category | Modules |
|---|---|
| Research and discovery (10) | Research Assistant, Literature Explorer, Hypothesis Generator, Experiment Studio, Knowledge Graph, Evidence Audit, Research & Critic, Research Reports, Research Projects, Autonomous Discovery |
| Reasoning and scientific computing (8) | Symbolic Reasoning Lab, Simulation Lab, Mathematical Reasoning, Machine Learning Lab, Equation Discovery, Experiment Optimization, Evaluation Benchmark, System Monitoring |
| Computational laboratories (14) | Statistical Testing, Correlation Analysis, Bootstrap Uncertainty, Monte Carlo Laboratory, Differential Equation Lab, Classification Lab, Clustering Lab, Neural Network Lab, Causal Adjustment Lab, Graph Analytics, Function Discovery, Numerical Optimization, ANOVA Laboratory, Principal Component Analysis |

## Technology stack

| Layer | Tools |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| AI | Groq API; default model `openai/gpt-oss-120b` |
| Logic and mathematics | Z3, SymPy |
| Scientific computing | NumPy, SciPy, scikit-learn, statsmodels, NetworkX |
| Retrieval | OpenAlex, PyPDF, lexical matching |
| Storage | SQLite |
| Frontend | HTML, CSS, JavaScript, SVG |
| Deployment | Docker, PowerShell |

## Installation (Windows)

Python 3.11 or 3.12 is recommended. Install Git and Python first.

```powershell
git clone https://github.com/anviee1122/Prometheus-ai.git
cd Prometheus-ai
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Set the following values in `.env` (never commit your real key):

```dotenv
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

An `OPENALEX_API_KEY` can also be configured when required by the service. Local computational labs do not require Groq.

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8010
```

Open <http://127.0.0.1:8010>. The included `install.ps1` and `start.ps1` scripts are alternative setup and launch methods. Use port 8010 because the current origin allowlist is tied to that port.

## Docker (local use)

```bash
docker build -t prometheus-nexus .
docker run --rm -p 127.0.0.1:8010:8010 --env-file .env -v prometheus-data:/data prometheus-nexus
```

The named volume preserves the container database. Docker deployment is provided as a configuration, not a verified production deployment.

## Research workflow

```mermaid
flowchart LR
    Q[Research question] --> E[Retrieve literature and PDF excerpts]
    E --> A[AI-assisted analysis]
    A --> V[Citation syntax audit]
    V --> H[Human review]
    H --> X[Export or design further experiments]
```

Local computation and formal reasoning can be run separately. OpenAlex retrieval combines recent and general search results, with up to four paper records; PDF retrieval selects up to two matching excerpts. Citation auditing flags invalid reference numbers and references without excerpts, not factual entailment.

## API reference

Interactive OpenAPI documentation: <http://127.0.0.1:8010/docs>.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/status` | Run and indexed-chunk counts, key configuration |
| GET | `/api/history` | Recent research history |
| POST | `/api/run` | Run a module with a mode and query |
| POST | `/api/upload` | Index a readable text PDF (multipart file) |

## Testing and evaluation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m pip check
```

The release includes computational example tests, exponential and quadratic accuracy tests, a finite-output neural test, citation tests and API tests covering status, entailment, counterexamples, origin rejection and invalid PDFs. API tests may be skipped if dependencies are missing; inspect the test summary rather than treating skipped tests as passes.

During V10.1 development, four local tests passed on Windows in 1.543 seconds. This is a historical development result, not a V11 performance benchmark. All 11 manual V11 acceptance checks were reported complete by the developer; the final V11 automated test transcript is not available here.

For academic evaluation, report numerical error on held-out data, logic correctness against known examples, retrieval relevance, citation accuracy against human-reviewed sources and execution time. Do not infer scientific validity from smoke tests alone.

## Project structure

```text
Prometheus-ai/
  main.py                  # API, retrieval, history, logic
  discovery.py             # Discovery, equation fitting, optimization
  upgrade.py               # Mathematics, ML and simulation
  lab.py                   # Computational laboratories
  research_quality.py      # Citation auditing
  static/index.html        # Nexus dashboard
  test_api.py              # API regression tests
  test_lab.py              # Computational tests
  test_research_quality.py # Citation tests
  requirements.txt
  Dockerfile
  install.ps1
  start.ps1
  .env.example
```

## Applications and future scope

Potential applications include literature exploration, engineering education, preliminary hypothesis development, statistical exploration and formal reasoning demonstrations. Future work includes semantic retrieval, claim-level evidence verification, independently evaluated symbolic discovery, reproducible benchmarks, authentication and secure multi-user deployment.

## Limitations and responsible use

- AI-generated claims, hypotheses and graphs may be incorrect; human verification is required. Experiments are proposed or simulated, not physically executed.
- Retrieval is lexical, not FAISS; agents are sequential, not LangGraph. Function discovery uses a fixed candidate library, not unrestricted symbolic regression. Neural models use scikit-learn MLP; convergence and generalization are not guaranteed. Causal adjustment depends on assumptions; optimization is not Bayesian.
- Groq rate limits remain unresolved. PDF excerpts may be sent to Groq during AI workflows. Do not upload confidential documents without authorization.
- PDFs must contain readable text; scanned and encrypted documents are unsupported. Uploads are limited to 15 MB, with indexing capped at 200 pages and 5,000 chunks per upload.
- The local database is not encrypted and the application has no user authentication. Keep the service bound to localhost. Existing request guards do not establish production security.
- No independent scientific validation or comprehensive production security audit has been completed.

## Author and license

Developed as an engineering research project by [anviee1122](https://github.com/anviee1122).

No license is specified here. Public availability alone does not grant an open-source license; a license should be selected explicitly by the repository owner.

