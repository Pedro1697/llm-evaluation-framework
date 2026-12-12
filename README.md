# LLM Evaluation Framework

A modular Python framework for evaluating Large Language Models (LLMs), detecting response quality regressions, and enforcing configurable quality gates.

The framework provides a standalone evaluation pipeline combining deterministic validation, LLM-as-a-Judge, golden datasets, regression testing, and observability. It is designed to support systematic evaluation of model and prompt changes without being tightly coupled to a specific LLM application.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-red)
![LangChain](https://img.shields.io/badge/LangChain-Integration-green)
![LangSmith](https://img.shields.io/badge/LangSmith-Observability-orange)
![CI](https://github.com/Pedro1697/llm-evaluation-framework/actions/workflows/ci.yml/badge.svg)

## Features

- **Golden dataset management:** structured test cases with schema validation, unique identifiers, expected answers, and source references.
- **Deterministic evaluation:** rule-based validation for numeric values, exact text, JSON objects, and response structure.
- **LLM-as-a-Judge:** semantic evaluation using structured model outputs and evaluation reasoning.
- **Evaluation orchestration:** automated response generation, evaluation routing, metrics calculation, and result persistence.
- **Regression testing:** comparison of evaluation runs to identify improvements, regressions, and unchanged results.
- **Configurable quality gates:** acceptance thresholds for pass rates, performance degradation, and individual test regressions.
- **Evaluation metadata:** model, judge, prompt, and dataset version tracking.
- **Observability:** optional LangSmith integration with nested execution traces and test-level metadata.
- **CLI:** evaluation and comparison commands with CI/CD-compatible exit codes.
- **Continuous integration:** automated unit testing through GitHub Actions.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core framework implementation |
| Pydantic v2 | Data models, configuration, and validation |
| LangChain | LLM integration and structured outputs |
| Anthropic Claude | Response generation and LLM-based evaluation |
| LangSmith | Execution tracing and observability |
| pytest | Automated unit testing |
| uv | Dependency and environment management |
| GitHub Actions | Continuous integration |
| JSON | Golden datasets and evaluation run persistence |

## Architecture

The framework separates dataset management, response generation, evaluation, metrics, regression analysis, persistence, and reporting into independent packages.

### Evaluation Pipeline

```mermaid
flowchart TD
    CFG[Evaluation Configuration] -.-> C
    CFG -.-> F
    CFG -.-> I

    A[Golden Dataset] --> B[Load and Validate Dataset]
    B --> C[Generate LLM Responses]
    C --> D{Evaluation Router}
    D -->|Deterministic| E[Deterministic Evaluator]
    D -->|LLM Judge| F[LLM-as-a-Judge]
    E --> G[Evaluation Results]
    F --> G
    G --> H[Calculate Metrics]
    H --> I[Create Evaluation Run]
    I --> J[Save Run as JSON]

    C -.-> LS[LangSmith Observability]
    D -.-> LS
    F -.-> LS
    I -.-> LS
```

The evaluation router selects the appropriate evaluation strategy for each test case. Results are aggregated into evaluation metrics and persisted alongside execution metadata.

LangSmith observability is optional and operates across the evaluation pipeline.

### Regression Testing Pipeline

```mermaid
flowchart TD
    A[Baseline Run JSON] --> C[Regression Engine]
    B[Candidate Run JSON] --> C
    C --> D[Compare Test Case Results]
    D --> E[Calculate Regression Metrics]
    E --> F[Run Comparison]
    F --> G[Generate Comparison Report]
    F --> H[Quality Gate Evaluation]
    I[Quality Gate Configuration] --> H
    H --> J{All Thresholds Met?}
    J -->|Yes| K[Passed - Exit Code 0]
    J -->|No| L[Failed - Exit Code 3]
```

Regression analysis compares individual test outcomes and aggregate pass rates between two evaluation runs. Quality gates determine whether the candidate satisfies the configured acceptance criteria.

## Repository Structure

```text
llm-evaluation-framework/
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
│   └── golden_dataset.json
├── src/
│   └── llm_evaluator/
│       ├── dataset/
│       ├── evaluation/
│       ├── generation/
│       ├── metrics/
│       ├── regression/
│       ├── reporting/
│       ├── storage/
│       ├── config.py
│       └── main.py
├── tests/
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

| Package | Responsibility |
|---|---|
| `dataset` | Dataset loading, schema definition, and validation |
| `generation` | Target LLM integration and response generation |
| `evaluation` | Evaluation strategies, routing, and orchestration |
| `metrics` | Evaluation metrics and aggregation |
| `regression` | Run comparison and quality gate evaluation |
| `storage` | Evaluation run models and persistence |
| `reporting` | Human-readable comparison reports |

Generated evaluation runs are stored locally in `runs/` and excluded from version control.

## Installation

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Anthropic API key
- LangSmith account and API key (optional)

### Clone the repository

```bash
git clone https://github.com/Pedro1697/llm-evaluation-framework.git
cd llm-evaluation-framework
```

### Install dependencies

```bash
uv sync --locked
```

## Environment Configuration

Create a `.env` file in the project root.

```dotenv
# Required
ANTHROPIC_API_KEY=

# Optional LangSmith observability
LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=
LANGSMITH_AGENT_ID=
LANGSMITH_AGENT_ENVIRONMENT=local
```

| Variable | Description |
|---|---|
| `ANTHROPIC_API_KEY` | Authentication for the target LLM and LLM judge |
| `LANGSMITH_TRACING` | Enables or disables execution tracing |
| `LANGSMITH_ENDPOINT` | LangSmith API endpoint |
| `LANGSMITH_API_KEY` | Authentication for LangSmith |
| `LANGSMITH_AGENT_ID` | Agent identifier when using agent-associated observability |
| `LANGSMITH_AGENT_ENVIRONMENT` | Environment associated with the agent configuration |

To enable LangSmith observability, set `LANGSMITH_TRACING=true` and provide the corresponding credentials and configuration.

LangSmith is not required for local evaluation or regression testing.

Never commit API keys or the `.env` file to version control.

## Golden Dataset

The initial golden dataset contains 15 evaluation cases based on the Attention Mechanisms and Transformers chapter of [Dive into Deep Learning](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html).

Each test case defines the information required to generate and evaluate an LLM response.

| Field | Description |
|---|---|
| `id` | Unique test case identifier |
| `category` | Evaluation category |
| `question` | Input provided to the target LLM |
| `expected_answer` | Reference answer or structured expected output |
| `evaluation_type` | Deterministic or LLM-based evaluation |
| `source_url` | Reference material |
| `validation_rule` | Rule required for deterministic evaluation |

### Deterministic Evaluation

Deterministic evaluators validate responses against predefined rules without requiring an additional LLM call.

| Validation rule | Description |
|---|---|
| `numeric_equal` | Numeric equality validation |
| `exact_match` | Exact text comparison |
| `json_exact` | Structured JSON object comparison |
| `two_sentences_and_phrase:<phrase>` | Validates sentence count and required phrase |

### LLM-as-a-Judge

LLM-based evaluation is used when deterministic validation is insufficient to assess semantic correctness.

The judge receives the original question, generated response, and expected answer. It returns a structured evaluation result containing a pass/fail decision and supporting reasoning.

This hybrid evaluation approach balances deterministic validation with semantic evaluation capabilities.

## Usage

### Execute an Evaluation

```bash
uv run --env-file .env llm-evaluator evaluate
```

The evaluation pipeline:

1. Loads and validates the golden dataset.
2. Generates responses using the configured target LLM.
3. Routes each response to the appropriate evaluator.
4. Aggregates evaluation results.
5. Calculates evaluation metrics.
6. Persists the evaluation run as JSON.

### Evaluation Configuration

The evaluation configuration is defined in `src/llm_evaluator/config.py`.

| Parameter | Purpose |
|---|---|
| `model_name` | Target LLM |
| `judge_model_name` | Model used for semantic evaluation |
| `prompt_version` | Prompt version metadata |
| `dataset_version` | Dataset version metadata |

Model and version configuration is currently managed through the Python configuration model.

Prompt and dataset versions are descriptive metadata used to identify evaluation runs. They do not automatically select different prompt templates or dataset files.

### Compare Evaluation Runs

Use two existing evaluation run files to perform regression analysis.

```bash
uv run llm-evaluator compare \
    --baseline runs/baseline.json \
    --candidate runs/candidate.json
```

Replace the example paths with the actual generated evaluation run filenames.

The comparison identifies four possible test case outcomes:

| Status | Baseline | Candidate |
|---|---|---|
| Regression | Passed | Failed |
| Improvement | Failed | Passed |
| Unchanged passed | Passed | Passed |
| Unchanged failed | Failed | Failed |

The comparison also reports baseline and candidate pass rates, pass rate differences, and aggregate outcome counts.

Evaluation runs must contain matching test case identifiers to support a valid comparison.

## Quality Gates

Quality gates determine whether a candidate evaluation run meets the configured acceptance criteria.

### Default Thresholds

| Parameter | Default | Description |
|---|---:|---|
| `min_pass_rate` | 0.80 | Minimum candidate pass rate |
| `max_pass_rate_drop` | 0.05 | Maximum allowed decrease of five percentage points |
| `max_regressions` | 0 | Maximum number of previously passing cases that may fail |

All configured conditions must be satisfied for the quality gate to pass.

An empty comparison is rejected.

### Custom Thresholds

Thresholds can be overridden through the CLI:

```bash
uv run llm-evaluator compare \
    --baseline runs/baseline.json \
    --candidate runs/candidate.json \
    --min-pass-rate 0.85 \
    --max-pass-rate-drop 0.05 \
    --max-regressions 1
```

This configuration requires a candidate pass rate of at least 85%, allows a maximum decrease of five percentage points, and permits at most one regression.

### CLI Exit Codes

| Exit code | Description |
|---:|---|
| 0 | Successful execution |
| 1 | Handled execution or configuration error |
| 2 | Invalid CLI arguments |
| 3 | Quality gate failure |

These exit codes allow external automation systems to distinguish quality gate failures from execution errors.

## Evaluation Run Persistence

Each evaluation run is persisted as a JSON artifact containing:

- Unique run identifier.
- Execution timestamp.
- Target model and judge model identifiers.
- Prompt and dataset version metadata.
- Individual evaluation results.
- Aggregated evaluation metrics.
- LangSmith trace identifier, when available.

Persisted runs support historical analysis and reproducible comparisons without requiring the original LLM calls to be executed again.

## Observability

The framework integrates with LangSmith to provide visibility into evaluation execution.

Observability capabilities include:

- End-to-end evaluation pipeline tracing.
- Nested traces for dataset evaluation and individual test cases.
- Target LLM and judge execution visibility.
- Model, prompt, and dataset metadata.
- Test case identifiers, categories, and evaluation strategies.
- Trace identifiers associated with persisted evaluation runs.

This enables developers to investigate evaluation failures and inspect the behavior of individual pipeline components.

## Testing

The framework includes automated unit tests covering:

- Dataset and configuration validation.
- Deterministic evaluation rules.
- Target LLM and judge integration using mocks.
- Evaluation routing and orchestration.
- Response generation.
- Metrics calculation and validation.
- Evaluation run persistence.
- Regression comparison.
- Quality gate validation.
- CLI behavior and error handling.
- Comparison reporting.

Execute the complete test suite:

```bash
uv run pytest
```

For concise output:

```bash
uv run pytest -q
```

Unit tests mock external LLM interactions to avoid API costs and dependencies on nondeterministic model responses.

## Continuous Integration

GitHub Actions automatically executes the unit test suite on pushes and pull requests targeting the `main` branch.

The CI workflow:

1. Checks out the repository.
2. Configures Python and uv.
3. Installs locked dependencies.
4. Executes pytest.
5. Reports success or failure.

The workflow verifies software correctness independently of external LLM services.

### Integration with External CI/CD Pipelines

The framework can also be used as a quality validation stage within an external LLM application's CI/CD pipeline.

For example, after generating a candidate evaluation run, an external pipeline can execute:

```yaml
- name: Validate LLM response quality
  run: |
    uv run llm-evaluator compare \
      --baseline baselines/approved.json \
      --candidate runs/candidate.json \
      --min-pass-rate 0.80 \
      --max-pass-rate-drop 0.05 \
      --max-regressions 0
```

This example assumes the framework is installed and both evaluation run artifacts are available.

If the candidate violates the configured quality thresholds, the command returns a nonzero exit code and the pipeline step fails.

Real LLM evaluation is intentionally separated from the framework's automated unit testing workflow to control API costs and avoid nondeterministic software CI failures.

## Design Principles

- **Modularity:** independent components with clearly defined responsibilities.
- **Extensibility:** separation of response generation and evaluation strategies through callable interfaces.
- **Reproducibility:** locked dependencies, structured datasets, persisted results, and execution metadata.
- **Testability:** dependency injection and mocked external services.
- **Observability:** traceable evaluation execution and individual test results.
- **Automation:** CLI interfaces and quality gates compatible with external CI/CD pipelines.

## Current Scope and Limitations

The current implementation focuses on a standalone evaluation and regression testing framework.

- The initial dataset is a domain-specific collection of 15 test cases.
- The built-in LLM provider integration uses Anthropic.
- Evaluation configuration is managed through Python configuration models.
- LLM-based evaluation remains subject to model variability and judge bias.
- Evaluation runs are persisted locally as JSON artifacts.
- Regression comparisons require matching test case identifiers.
- Version metadata identifies evaluation configurations but does not automatically resolve versioned resources.

The framework is designed to support further extensions without requiring changes to its core evaluation and regression responsibilities.

## Future Extensions

Potential extensions include:

- Additional LLM provider adapters.
- External dataset configuration and version selection.
- Evaluation of RAG pipelines and agentic systems.
- Retrieval-specific evaluation metrics.
- Latency and token-cost tracking in evaluation artifacts.
- Parallel evaluation execution.
- Additional persistence backends.
- Automated experiment management.

## Author

Pedro Aguilar

Developed as a standalone engineering project focused on LLM evaluation, regression testing, software quality, and LLMOps.