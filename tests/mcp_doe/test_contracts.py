from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

import pytest

try:
    from pydantic.v1 import ValidationError
except ImportError:  # pragma: no cover
    from pydantic import ValidationError

from mcp_doe.mcp_contracts import (
    EstimateDoeParametersRequest,
    ProposeDoeExperimentsRequest,
)


def _estimate_payload(
    conditions: Dict[str, Dict[str, float]],
    measurements: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "contract_version": "1.0",
        "model_spec": _dynamic_model_spec(),
        "conditions": deepcopy(conditions),
        "measurements": deepcopy(measurements),
    }


def _propose_payload(
    conditions: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    return {
        "contract_version": "1.0",
        "model_spec": _dynamic_model_spec(),
        "condition_ranges": {
            "A": [0.1, 5.0],
            "B": [0.1, 5.0],
            "E": [0.1, 5.0],
            "temperature": [0.0, 100.0],
        },
        "parameters": {
            "q": 818.4,
            "K_A": 0.42,
            "K_B": 0.67,
        },
        "history": {
            "conditions": deepcopy(conditions),
            "timestamps": {
                "experiment 1": [3.0, 6.0, 9.0],
                "experiment 2": [3.0, 6.0, 9.0],
            },
        },
        "proposal_config": {
            "n_proposals": 2,
            "timestamps": [1.0, 5.0, 9.0, 13.0],
            "iterations": 8,
            "criterion": "D",
            "seed": 42,
        },
    }


def _dynamic_model_spec() -> Dict[str, Any]:
    return {
        "states": ["A", "B", "E"],
        "parameters": {
            "q": [100.0, 2000.0],
            "K_A": [0.01, 2.0],
            "K_B": [0.01, 2.0],
        },
        "initial_state": {
            "A": "A0",
            "B": "B0",
            "E": "E0",
        },
        "algebraics": {
            "rate": "E * q * A / (K_A + A) * B / (K_B + B)",
        },
        "rhs": {
            "A": "-rate",
            "B": "-rate",
            "E": "0",
        },
        "observables": {
            "A": "A",
        },
    }


def test_estimate_request_applies_defaults(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload.pop("contract_version")

    parsed = EstimateDoeParametersRequest.parse_obj(payload)

    assert parsed.contract_version == "1.0"
    assert parsed.optimizer.iterations == 512
    assert parsed.optimizer.dtype == "float32"


def test_estimate_request_rejects_bad_contract_version(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["contract_version"] = "2.0"

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_estimate_request_rejects_unknown_field(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["extra_field"] = "unknown"

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_estimate_request_rejects_legacy_model_identifier(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["model_identifier"] = "enzyme_model_from_dict_v1"

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_estimate_request_rejects_legacy_parameter_ranges(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["parameter_ranges"] = {
        "q": [100.0, 2000.0],
        "K_A": [0.01, 2.0],
        "K_B": [0.01, 2.0],
    }

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_estimate_request_rejects_missing_model_spec_parameters(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["model_spec"].pop("parameters")

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_estimate_request_rejects_non_finite_value(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["conditions"]["experiment 1"]["A"] = float("inf")

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_estimate_request_rejects_mismatched_labels(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["measurements"]["extra"] = payload["measurements"]["experiment 1"]

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_estimate_request_rejects_unsorted_timestamps(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["measurements"]["experiment 1"]["timestamps"] = [3.0, 2.0, 9.0]

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_estimate_request_rejects_mismatched_measurement_lengths(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["measurements"]["experiment 1"]["measurements"] = [0.5, 0.4]

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_propose_request_rejects_missing_seed(
    conditions_fixture: Dict[str, Dict[str, float]],
) -> None:
    payload = _propose_payload(conditions_fixture)
    payload["proposal_config"].pop("seed")

    with pytest.raises(ValidationError):
        ProposeDoeExperimentsRequest.parse_obj(payload)


def test_propose_request_rejects_invalid_n_proposals(
    conditions_fixture: Dict[str, Dict[str, float]],
) -> None:
    payload = _propose_payload(conditions_fixture)
    payload["proposal_config"]["n_proposals"] = 0

    with pytest.raises(ValidationError):
        ProposeDoeExperimentsRequest.parse_obj(payload)


def test_propose_request_rejects_invalid_criterion(
    conditions_fixture: Dict[str, Dict[str, float]],
) -> None:
    payload = _propose_payload(conditions_fixture)
    payload["proposal_config"]["criterion"] = "X"

    with pytest.raises(ValidationError):
        ProposeDoeExperimentsRequest.parse_obj(payload)


def test_propose_request_rejects_history_alignment_mismatch(
    conditions_fixture: Dict[str, Dict[str, float]],
) -> None:
    payload = _propose_payload(conditions_fixture)
    payload["history"]["timestamps"].pop("experiment 2")

    with pytest.raises(ValidationError):
        ProposeDoeExperimentsRequest.parse_obj(payload)


def test_propose_request_rejects_legacy_model_identifier(
    conditions_fixture: Dict[str, Dict[str, float]],
) -> None:
    payload = _propose_payload(conditions_fixture)
    payload["model_identifier"] = "enzyme_model_from_dict_v1"

    with pytest.raises(ValidationError):
        ProposeDoeExperimentsRequest.parse_obj(payload)


def test_propose_request_rejects_legacy_parameter_ranges(
    conditions_fixture: Dict[str, Dict[str, float]],
) -> None:
    payload = _propose_payload(conditions_fixture)
    payload["parameter_ranges"] = {
        "q": [100.0, 2000.0],
        "K_A": [0.01, 2.0],
        "K_B": [0.01, 2.0],
    }

    with pytest.raises(ValidationError):
        ProposeDoeExperimentsRequest.parse_obj(payload)


def test_propose_request_rejects_invalid_model_spec_parameter_bounds(
    conditions_fixture: Dict[str, Dict[str, float]],
) -> None:
    payload = _propose_payload(conditions_fixture)
    payload["model_spec"]["parameters"]["q"] = [2000.0, 100.0]

    with pytest.raises(ValidationError):
        ProposeDoeExperimentsRequest.parse_obj(payload)


def test_estimate_request_requires_model_spec(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload.pop("model_spec")

    with pytest.raises(ValidationError):
        EstimateDoeParametersRequest.parse_obj(payload)


def test_propose_request_requires_model_spec(
    conditions_fixture: Dict[str, Dict[str, float]],
) -> None:
    payload = _propose_payload(conditions_fixture)
    payload.pop("model_spec")

    with pytest.raises(ValidationError):
        ProposeDoeExperimentsRequest.parse_obj(payload)


def test_estimate_request_is_valid_when_model_spec_is_provided(
    conditions_fixture: Dict[str, Dict[str, float]],
    measurements_fixture: Dict[str, Dict[str, Any]],
) -> None:
    payload = _estimate_payload(conditions_fixture, measurements_fixture)
    payload["model_spec"] = _dynamic_model_spec()

    parsed = EstimateDoeParametersRequest.parse_obj(payload)
    assert parsed.model_spec is not None


def test_propose_request_is_valid_when_model_spec_is_provided(
    conditions_fixture: Dict[str, Dict[str, float]],
) -> None:
    payload = _propose_payload(conditions_fixture)
    payload["model_spec"] = _dynamic_model_spec()

    parsed = ProposeDoeExperimentsRequest.parse_obj(payload)
    assert parsed.model_spec is not None
