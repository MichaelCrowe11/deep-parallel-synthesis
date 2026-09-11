# Deep Parallel Synthesis

Deep Parallel Synthesis is a Python sketch, for people studying multi-chain reasoning designs, of a scheme that runs several reasoning chains on a question side by side, checks them with logic and algebra rules, and merges the survivors.

## Status

`experimental`. The scheme is not connected to any language model. In `dps_core.py`, the function that should produce each reasoning step carries the comment "This would integrate with the actual LLM. For now, returning a placeholder" and returns a fixed sentence built from the reasoning type and the first fifty characters of the prompt. There is no trained model in this repository: `dps/model.py` wraps a third-party base model (`meta-llama/Llama-3.1-70B` by default) with extra layers whose weights are randomly initialised, and no checkpoint is committed or linked. The training script exists but we have no evidence it has ever been run, and it references `configs/deepspeed_config.json`, which is not in the repository. `pip install -e .` fails (see below). The API server, the vLLM inference server, the training script, and the web interface all need dependencies that are not present after a plain install, and we did not run them.

## Install and first run

We ran this on 2026-09-10 with Python 3.13.14 on macOS, in a fresh virtual environment.

```bash
git clone https://github.com/MichaelCrowe11/deep-parallel-synthesis.git
cd deep-parallel-synthesis
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Output:

```
error: Multiple top-level packages discovered in a flat-layout: ['web', 'k8s', 'dps', 'api', 'eval', 'data', 'deploy', 'serving', 'configs', 'monitoring'].
ERROR: Failed to build 'file:///.../deep-parallel-synthesis' when getting requirements to build editable
```

The package does not install as an editable package because `pyproject.toml` has no package discovery settings. Even if that were fixed, its dependency list includes `vllm`, `deepspeed`, and `flash-attn`, which do not install on macOS. What we could run instead was the reasoning core straight from the clone, with only its direct imports installed:

```bash
pip install torch numpy sympy transformers pytest pytest-asyncio
```

```
torch 2.14.0 sympy 1.14.0 numpy 2.5.3
transformers 5.17.0
```

`transformers` is needed only because `dps/__init__.py` imports `dps/model.py`, which imports it at module load; it is not used by the core.

First run. Save this as `rain.py` in the repository root and run `PYTHONPATH=. python rain.py`:

```python
import asyncio
from dps_core import DPSCore

core = DPSCore(num_chains=2, max_depth=2)
result = asyncio.run(core.reason("What causes rain?"))
print(result["response"])
print("confidence:", round(result["confidence"], 3))
print("chains:", len(result["reasoning_chains"]))
print("first step:", result["reasoning_chains"][0]["steps"][0]["content"])
```

Output from our run (one `INFO` log line from the logger omitted):

```
Through causal analysis:
• Based on causal reasoning: From 'What causes rain?...', concluded with 0.85 confidence.
• Based on systematic reasoning: From 'What causes rain?...', concluded with 0.85 confidence.

Synthesis: Combined 2 reasoning chains with average confidence 0.85
confidence: 0.855
chains: 2
first step: Causal step 1: Tracing cause-effect relationships in What causes rain?...
```

That output is the placeholder text described under Status. The confidence numbers come from constants in the code (`0.9` per step, scaled by `0.95`), not from any evaluation of the answer.

Tests we ran:

```bash
python -m pytest -q tests/test_dps_core.py tests/test_validator.py
```

```
4 failed, 28 passed in 2.11s
```

The four failures are in `tests/test_validator.py`: `TestMathematicalValidator::test_simple_expression`, `TestMathematicalValidator::test_invalid_expression`, `TestScientificValidator::test_theoretical_alignment`, and `TestScientificValidator::test_extract_propositions`. `tests/test_dps_core.py` passes 13 of 13. We did not run `tests/test_api_integration.py`; it imports the API server, which needs `fastapi`, `jwt`, `redis`, `motor`, `prometheus_client`, `ollama`, and more.

Entry points we tried and how they stopped:

```
python scripts/train.py --help      -> ModuleNotFoundError: No module named 'deepspeed'
python dps_main.py --help           -> ModuleNotFoundError: No module named 'uvicorn'
python scripts/inference.py --help  -> ModuleNotFoundError: No module named 'vllm'
python -c "import api.dps_api_server" -> ModuleNotFoundError: No module named 'fastapi'
```

Steps we did not run: the training script, the vLLM inference server, the FastAPI server, the Docker builds, the Kubernetes and Fly.io deployments, the web interface under `web/`, and the benchmark script.

## What runs today

- `dps_core.py`: `DPSCore.reason(prompt)` creates N `ReasoningChain` objects, picks reasoning types from keywords in the prompt (`_select_reasoning_types`, a word list), fills each chain with placeholder steps, shares metadata between chains whose constant confidence clears a threshold (`_cross_pollinate`), drops chains below `validation_threshold` (`_validate_chains`), and joins the rest into a text block (`_synthesize_results`). Covered by `tests/test_dps_core.py` (13 tests, all passing).
- `dps/validator.py`: `LogicalValidator` extracts propositions from text with regular expressions and checks them for contradictions with SymPy's `satisfiable`; `MathematicalValidator` parses expressions with SymPy; `ScientificValidator` combines them with evidence counting. Covered by `tests/test_validator.py` (19 tests, 15 passing, 4 failing as listed above).
- `dps/reasoning.py`: `ReasoningNode`, `ReasoningChain`, and `ParallelReasoningChains` data structures for trees of reasoning steps, with `difflib`-based similarity for finding convergence points and a pruning method. No test file exercises this module directly.
- `dps/model.py`: `DPSConfig` and the `ParallelSynthesisLayer` and `DPSModel` classes (PyTorch modules). They construct; they have not been trained or run here.
- `api/model_manager.py`: a `ModelManager` that can load models through Ollama, Hugging Face `transformers`, or an OpenAI-compatible HTTP endpoint. Imports `ollama`, `psutil`, `httpx`, and `huggingface_hub`. Not run here. The API server uses it to load and list models; the reasoning endpoint still calls `DPSCore.reason`, so model output does not feed the chains.

## Roadmap

Not built. The old README, `SYSTEM_REVIEW_PHASE3.md`, and `DEPLOYMENT.md` describe a trained model, a vLLM server, a web interface, monitoring, and cloud deployment. Treat all of that as intent. The step that would turn this into a working scheme, replacing the placeholder in `DPSCore._generate_reasoning_step` with a call to a model, has not been written.

## Limits

This is not a model and it does not reason. It is scaffolding around a placeholder, plus a rule-based checker built on SymPy and regular expressions. It must not be used to produce, validate, or score scientific claims. The confidence and quality numbers it prints are constants and averages of constants. The `DPSModel` class has no trained weights anywhere; the base model it names is a third-party model that would have to be downloaded separately and needs hardware this repository does not provide for. The training configuration references files that do not exist. Nothing has been evaluated on real data; the benchmark and evaluation modules under `benchmarks/` and `eval/` were not run. The API server has authentication code (`api/auth_manager.py`) that has not had a security review; it writes a JWT signing key to a local file at first start, and `docker-compose.yml` sets the Grafana admin password to `admin`. Do not expose any of it on a network. `pyproject.toml` describes the project as based on "GPT-120B OSS" while the code defaults to `meta-llama/Llama-3.1-70B` and `dps_main.py` defaults to Ollama `llama3.1:70b`; none of these is wired to the reasoning core.

## License and contact

No license file is present in this repository. The old README said MIT and `web/package.json` says MIT, but `pyproject.toml` carries no license field and there is no `LICENSE` file, so no license is granted until one is added. Contact the maker before reusing the code.

Contact: michael@crowelogic.com
