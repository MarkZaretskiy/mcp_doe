# mcp_doe

`mcp_doe` is a FastMCP server that exposes **Design of Experiments (DoE)** workflows from the local `doe` package over MCP.

It currently supports two tools:

- `fit_parameters`: fit kinetic parameters from historical experiment data.
- `propose_doe_experiments`: propose new conditions using Fisher-information optimization.

The implementation is contract-first, with strict pydantic validation and stable response envelopes.

Before starting clone doe repo at the root of this one:
```bash
git clone git@github.com:mborisyak/doe.git
```

## Table of Contents

- [Current Scope](#current-scope)
- [Architecture](#architecture)
- [Directory Layout](#directory-layout)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Running the MCP Server](#running-the-mcp-server)
- [Tool Contracts (v1.0)](#tool-contracts-v10)
- [Dynamic model_spec format (enzyme_model_from_dict_v1)](#dynamic-model_spec-format-enzyme_model_from_dict_v1)
- [Response Envelope](#response-envelope)
- [Error Handling](#error-handling)
- [Determinism](#determinism)
- [Validation Rules](#validation-rules)
- [Testing and Quality](#testing-and-quality)
- [Troubleshooting](#troubleshooting)
- [Extending the Server](#extending-the-server)
- [Related Docs](#related-docs)

## Current Scope


- `contract_version`: `1.0`
- `model_identifier`:
  - `simple_enzyme_v1`
  - `enzyme_model_from_dict_v1`
- parameter names: `q`, `K_A`, `K_B`
- condition fields: `A`, `B`, `E`, `temperature`

The model is implemented in-process (`SimpleEnzymeModel`) and backed by the local `doe` package in this repository.
The engine resolves models from `model_identifier` through a registry/factory map.
For `enzyme_model_from_dict_v1`, `model_spec` is required and instantiated as DOE `CustomODESystem`.

## Architecture

`mcp_doe` follows the following patter of files:

1. `server.py`
   - FastMCP server creation
   - tool registration
2. `mcp_tools.py`
   - request validation
   - service-level orchestration
   - mapping exceptions to MCP error envelopes
3. `mcp_contracts.py`
   - request/response schema models
   - contract versioning constants
   - validation rules
4. `mcp_engine.py`
   - domain execution (MLE + Fisher proposal)
   - metadata construction
   - numeric sanity checks
5. `mcp_errors.py`
   - envelope helpers (`success_response`, `error_response`)
   - domain exception type (`ToolExecutionError`)

Execution flow:

`MCP tool call -> pydantic parse/validate -> DoeEngine -> typed response -> MCP envelope`

## Directory Layout

```text
.
├── src/mcp_doe/
│   ├── __init__.py
│   ├── __main__.py
│   ├── server.py
│   ├── mcp_contracts.py
│   ├── mcp_tools.py
│   ├── mcp_engine.py
│   └── mcp_errors.py
├── tests/mcp_doe/
│   ├── conftest.py
│   ├── test_contracts.py
│   ├── test_tools.py
│   └── test_engine.py
├── tests/fixtures/
│   ├── conditions_example.json
│   ├── measurements_example.json
│   ├── estimate_request_v1.json
│   └── propose_request_v1.json
└── assets/
    ├── MCP_FASTMCP_SPEC.md
    ├── MCP_TOOL_CONTRACTS_V1.md
    └── MCP_TEST_SPEC.md
```

## Prerequisites

- Python 3.11+
- [Pixi](https://pixi.sh)
- local checkout of this repository (includes local `doe/` package)

## Quick Start

```bash
pixi run setup
pixi run test
```

The `setup` task validates that required imports are available in the environment.

## Running the MCP Server

Preferred:

```bash
pixi run run
```

Equivalent:

```bash
python -m mcp_doe
```

Also available as console script after install:

```bash
mcp-doe
```

The server uses stdio transport via FastMCP.

## Tool Contracts (v1.0)

### 1) `fit_parameters`

Fits model parameters from historical data using `doe.inference.maximum_likelihood_estimate`.

#### Request fields

- `contract_version` (optional, default: `"1.0"`)
- `model_identifier` (optional, default: `"simple_enzyme_v1"`)
- `model_spec` (optional for built-in model, required when `model_identifier == "enzyme_model_from_dict_v1"`; must follow `CustomODESystem` schema)
- `conditions` (required): map `label -> {A, B, E, temperature}`
- `measurements` (required): map `label -> {timestamps[], measurements[]}`
- `parameter_ranges` (required): `{q: [low, high], K_A: [...], K_B: [...]}`
- `initial_parameters` (optional): `{q, K_A, K_B}`
- `optimizer` (optional):
  - `iterations` (default `512`)
  - `rtol` (default `1e-6`)
  - `dtype` (`"float32"` or `"float64"`, default `"float32"`)

#### Example request

```json
{
  "contract_version": "1.0",
  "model_identifier": "simple_enzyme_v1",
  "conditions": {
    "experiment 1": {"A": 1.0, "B": 2.0, "E": 1.0, "temperature": 10.0},
    "experiment 2": {"A": 1.0, "B": 1.2, "E": 1.0, "temperature": 50.0}
  },
  "measurements": {
    "experiment 1": {
      "timestamps": [3.0, 6.0, 9.0],
      "measurements": [0.5368, 0.4134, 0.3104]
    },
    "experiment 2": {
      "timestamps": [3.0, 6.0, 9.0],
      "measurements": [0.5427, 0.3294, 0.2296]
    }
  },
  "parameter_ranges": {
    "q": [100.0, 2000.0],
    "K_A": [0.01, 2.0],
    "K_B": [0.01, 2.0]
  },
  "optimizer": {"iterations": 64, "rtol": 1e-6, "dtype": "float32"}
}
```

#### Success data payload

```json
{
  "contract_version": "1.0",
  "parameters": {"q": 818.4, "K_A": 0.42, "K_B": 0.67},
  "loss_trace": [0.19, 0.08, 0.04],
  "predictions": {
    "experiment 1": [0.54, 0.40, 0.32],
    "experiment 2": [0.55, 0.34, 0.24]
  },
  "metadata": {
    "model_identifier": "simple_enzyme_v1",
    "model_version": "1.0.0",
    "solver": {
      "id": "optax.lbfgs",
      "configuration": {"iterations": 64, "rtol": 1e-6, "dtype": "float32"}
    },
    "units_map": {
      "time": "s",
      "temperature": "C",
      "solution_volume": "mL",
      "concentration": "mM"
    },
    "warnings": [],
    "diagnostics": {"num_experiments": 2, "num_timestamps": {"experiment 1": 3, "experiment 2": 3}},
    "deterministic": true,
    "seed": null,
    "tool_contract_version": "1.0"
  }
}
```

### 2) `propose_doe_experiments`

Proposes new experiment conditions via `doe.doe.Fisher.propose`.

#### Request fields

- `contract_version` (optional, default: `"1.0"`)
- `model_identifier` (optional, default: `"simple_enzyme_v1"`)
- `model_spec` (optional for built-in model, required when `model_identifier == "enzyme_model_from_dict_v1"`; must follow `CustomODESystem` schema)
- `condition_ranges` (required): bounds for `A`, `B`, `E`, `temperature`
- `parameter_ranges` (required): bounds for `q`, `K_A`, `K_B`
- `parameters` (required): current parameter estimate `{q, K_A, K_B}`
- `history` (required):
  - `conditions`: map `label -> condition`
  - `timestamps`: map `label -> [t1, t2, ...]`
- `proposal_config` (required):
  - `n_proposals` (>= 1)
  - `timestamps` (proposal timestamps)
  - `iterations` (default `64`)
  - `criterion` (`"D"` or `"A"`, default `"D"`)
  - `regularization` (optional float)
  - `seed` (required)

#### Example request

```json
{
  "contract_version": "1.0",
  "model_identifier": "simple_enzyme_v1",
  "condition_ranges": {
    "A": [0.1, 5.0],
    "B": [0.1, 5.0],
    "E": [0.1, 5.0],
    "temperature": [0.0, 100.0]
  },
  "parameter_ranges": {
    "q": [100.0, 2000.0],
    "K_A": [0.01, 2.0],
    "K_B": [0.01, 2.0]
  },
  "parameters": {"q": 818.4, "K_A": 0.42, "K_B": 0.67},
  "history": {
    "conditions": {
      "experiment 1": {"A": 1.0, "B": 2.0, "E": 1.0, "temperature": 10.0},
      "experiment 2": {"A": 1.0, "B": 1.2, "E": 1.0, "temperature": 50.0}
    },
    "timestamps": {
      "experiment 1": [3.0, 6.0, 9.0],
      "experiment 2": [3.0, 6.0, 9.0]
    }
  },
  "proposal_config": {
    "n_proposals": 3,
    "timestamps": [1.0, 5.0, 9.0, 13.0, 17.0, 21.0, 25.0, 29.0],
    "iterations": 64,
    "criterion": "D",
    "seed": 12345
  }
}
```

#### Success data payload

```json
{
  "contract_version": "1.0",
  "proposed_conditions": [
    {"A": 2.4, "B": 4.7, "E": 0.8, "temperature": 63.2},
    {"A": 0.6, "B": 3.5, "E": 1.7, "temperature": 22.4}
  ],
  "encoded_proposals": [
    [0.22, 1.4, -0.5, 0.71],
    [-1.31, 0.88, 0.09, -0.96]
  ],
  "loss_trace": [12.8, 10.1, 8.3],
  "metadata": {
    "model_identifier": "simple_enzyme_v1",
    "model_version": "1.0.0",
    "solver": {
      "id": "fisher.armijo",
      "configuration": {"criterion": "D", "iterations": 64, "regularization": null}
    },
    "units_map": {
      "time": "s",
      "temperature": "C",
      "solution_volume": "mL",
      "concentration": "mM"
    },
    "warnings": [],
    "diagnostics": {"history_experiments": 2, "proposal_count": 2},
    "deterministic": true,
    "seed": 12345,
    "tool_contract_version": "1.0"
  }
}
```

### Dynamic model_spec format (enzyme_model_from_dict_v1)

Dynamic model specs are passed directly to DOE `CustomODESystem`.

Example:

```json
{
  "states": ["A", "B", "E"],
  "parameters": {
    "q": [100.0, 2000.0],
    "K_A": [0.01, 2.0],
    "K_B": [0.01, 2.0]
  },
  "initial_state": {
    "A": "A0",
    "B": "B0",
    "E": "E0"
  },
  "algebraics": {
    "rate": "E * q * A / (K_A + A) * B / (K_B + B)"
  },
  "rhs": {
    "A": "-rate",
    "B": "-rate",
    "E": "0"
  },
  "observables": {
    "A": "A"
  }
}
```

Notes:

- Legacy dynamic fields (`spec_version`, `parameter_names`, `state_names`, `condition_names`, `observe`, `rhs.derivatives`) are not used in current runtime.
- No compatibility adapter is enabled; send the `CustomODESystem` schema above.

## Response Envelope

All tools return a top-level envelope.

Success:

```json
{
  "ok": true,
  "data": {}
}
```

Error:

```json
{
  "ok": false,
  "error": {
    "code": "validation_error",
    "message": "Request payload failed schema validation.",
    "details": {}
  }
}
```

## Error Handling

### Common error codes

- `validation_error`
  - schema or value-level validation failure (pydantic)
- `execution_failed`
  - known DoE execution failure wrapped by engine
- `numeric_instability`
  - non-finite values or out-of-range decoded proposals
- `internal_error`
  - unexpected service-layer failure (sanitized details only)

### Exception mapping behavior

- `ValidationError` -> `validation_error`
- `ToolExecutionError` -> mapped code/message/details as-is
- unhandled exceptions -> `internal_error` with `{"type": "<ExceptionName>"}` details

## Determinism

- `fit_parameters` is deterministic for fixed inputs.
- `propose_doe_experiments` is deterministic for fixed request + `proposal_config.seed`.
- seed is required for proposal flow and echoed in response metadata.

## Validation Rules

Core validations enforced in `mcp_contracts.py`:

- finite numeric values only (`NaN`/`inf` rejected)
- no unknown fields (strict models, `extra="forbid"`)
- non-empty conditions/measurements/history
- label-set alignment:
  - `conditions` == `measurements`
  - `history.conditions` == `history.timestamps`
- timestamp constraints:
  - min length: 2
  - strictly increasing
- measurement/timestamp length match
- range constraints:
  - exact required keys
  - exactly two values per range
  - `high > low`
- `proposal_config.criterion` must be `A` or `D`
- `proposal_config.n_proposals >= 1`

## Testing and Quality

Run everything:

```bash
pixi run test
pixi run lint
```

Focused MCP tests:

```bash
pixi run python -m pytest tests/mcp_doe -q
```

Test suite covers:

- request contract validation and defaults
- response envelope shape stability
- structured error mapping
- engine-level finite outputs and range checks
- deterministic seeded proposal behavior

## Troubleshooting

### `ModuleNotFoundError: No module named 'jax'`

Use the Pixi environment:

```bash
pixi run test
```

### `ModuleNotFoundError: No module named 'sympy'`

`CustomODESystem` requires `sympy`. Ensure dependencies are installed in the Pixi environment:

```bash
pixi run setup
```

### `doe` import-path differences

`mcp_engine.py` includes fallback imports to support both package layouts:

- `doe.common` / `doe.inference` / `doe.doe`
- `doe.doe.common` / `doe.doe.inference` / `doe.doe.doe`

This avoids environment-specific import failures during test collection.

### GPU warning from JAX

A warning may appear when a GPU exists but CUDA-enabled `jaxlib` is not installed. The server runs on CPU by default and this warning is non-fatal.

## Extending the Server

When adding new models or tools:

1. Add/extend request and response contracts in `mcp_contracts.py`.
2. Keep transport logic in `server.py` minimal.
3. Implement domain logic in `mcp_engine.py`.
4. Map new domain errors with `ToolExecutionError`.
5. Add tests for:
   - schema validation failures
   - shape stability
   - deterministic behavior
   - error mapping
6. For any breaking contract change, bump `contract_version` and update docs/tests together.
