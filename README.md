# Prometheus AI V10 — integrated local research prototype
32 modules: 18 inherited from V4 plus 14 local computational labs. Windows: run install.ps1, copy the V4 .env into this directory, then run start.ps1. Open http://127.0.0.1:8010. Python 3.11 or 3.12 recommended. Run local tests with .venv\Scripts\python.exe -m unittest test_lab -v.

Existing Groq behavior is retained; rate limits remain unresolved. Local labs do not call Groq. PDF excerpts may be sent to Groq in AI workflows. Keep server bound to localhost; no authentication or database encryption. Separate database by default. No automatic migration.

This is a prototype, not production-ready. Frontend is plain HTML/JS; retrieval is lexical, not FAISS. Agent workflow is sequential, not LangGraph. Function discovery uses fixed candidates, not PySR. Neural lab uses scikit-learn MLP, not PyTorch; convergence is not guaranteed. Causal adjustment requires assumptions. Numerical optimization is not Bayesian. No independent scientific verification. Live API, Windows and full backend integration have not been tested here. Local example smoke tests and Python syntax checks passed; neural example emitted a convergence warning.
