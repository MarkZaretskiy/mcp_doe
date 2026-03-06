from __future__ import annotations

from collections import namedtuple
from pathlib import Path
from typing import Any, Dict, Iterable, List

import jax
import jax.numpy as jnp
import numpy as np

try:
    from doe.common import (
        Conditions,
        CustomODESystem,
        ODEModel,
    )
    from doe.doe import Fisher
    from doe.inference import maximum_likelihood_estimate
except ImportError:  # pragma: no cover
    from doe.doe.common import (
        Conditions,
        CustomODESystem,
        ODEModel,
    )
    from doe.doe.doe import Fisher
    from doe.doe.inference import maximum_likelihood_estimate

from .mcp_contracts import (
    DEFAULT_UNITS_MAP,
    DYNAMIC_MODEL_IDENTIFIER,
    REQUIRED_CONDITION_NAMES,
    REQUIRED_PARAMETER_NAMES,
    Condition,
    EstimateDoeParametersRequest,
    EstimateDoeParametersResponse,
    ProposeDoeExperimentsRequest,
    ProposeDoeExperimentsResponse,
    RunMetadata,
)
from .mcp_errors import ToolExecutionError

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOE_ROOT = REPO_ROOT / "doe"

ParameterTuple = namedtuple("Parameters", REQUIRED_PARAMETER_NAMES)


def _read_model_version(doe_root: Path) -> str:
    pyproject_path = doe_root / "pyproject.toml"
    if not pyproject_path.exists():
        return "unknown"

    try:
        with pyproject_path.open("rb") as stream:
            data = tomllib.load(stream)
        return str(data["project"]["version"])
    except Exception:
        return "unknown"


def _ensure_finite_values(name: str, values: Iterable[float]) -> None:
    for value in values:
        if not np.isfinite(value):
            raise ToolExecutionError(
                code="numeric_instability",
                message="Non-finite numeric value encountered during computation.",
                details={"field": name},
            )


def _invalid_model_spec(
    message: str,
    details: Dict[str, Any] | None = None,
) -> ToolExecutionError:
    return ToolExecutionError(
        code="invalid_model_spec",
        message=message,
        details=details,
    )


class DoeEngine:
    def __init__(
        self,
        doe_root: Path = DEFAULT_DOE_ROOT,
    ) -> None:
        self.doe_root = doe_root
        self.model_version = _read_model_version(doe_root)

    def _create_model(
        self,
        model_spec: Dict[str, Any],
    ) -> ODEModel[ParameterTuple]:
        if len(model_spec) == 0:
            raise _invalid_model_spec("model_spec must be a non-empty object.")
        try:
            return CustomODESystem(model_spec)
        except Exception as exc:
            raise _invalid_model_spec(
                "Failed to construct CustomODESystem from model_spec.",
                details={"type": type(exc).__name__},
            ) from exc

    @staticmethod
    def _dtype_from_name(dtype_name: str) -> Any:
        if dtype_name == "float64":
            return jnp.float64
        return jnp.float32

    @staticmethod
    def _condition_tuple(condition: Condition) -> Conditions:
        return Conditions(
            A=float(condition.A),
            B=float(condition.B),
            E=float(condition.E),
            temperature=float(condition.temperature),
        )

    @staticmethod
    def _parameter_tuple(values: Dict[str, float]) -> ParameterTuple:
        return ParameterTuple(
            *[float(values[name]) for name in REQUIRED_PARAMETER_NAMES]
        )

    @staticmethod
    def _parameter_ranges_from_model_spec(model_spec: Dict[str, Any]) -> ParameterTuple:
        parameters = model_spec.get("parameters")
        if not isinstance(parameters, dict):
            raise _invalid_model_spec("model_spec.parameters must be an object.")

        required = set(REQUIRED_PARAMETER_NAMES)
        provided = set(parameters.keys())
        if provided != required:
            missing = sorted(required - provided)
            extra = sorted(provided - required)
            details: Dict[str, Any] = {}
            if missing:
                details["missing_keys"] = missing
            if extra:
                details["unexpected_keys"] = extra
            raise _invalid_model_spec(
                "model_spec.parameters keys mismatch.",
                details=details or None,
            )

        cleaned: Dict[str, List[float]] = {}
        for name in REQUIRED_PARAMETER_NAMES:
            bounds = parameters[name]
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise _invalid_model_spec(
                    f"model_spec.parameters.{name} must have exactly two values."
                )

            try:
                low = float(bounds[0])
                high = float(bounds[1])
            except (TypeError, ValueError) as exc:
                raise _invalid_model_spec(
                    f"model_spec.parameters.{name} must contain numeric values."
                ) from exc

            if not np.isfinite(low) or not np.isfinite(high):
                raise _invalid_model_spec(
                    f"model_spec.parameters.{name} bounds must be finite."
                )
            if high <= low:
                raise _invalid_model_spec(
                    f"model_spec.parameters.{name} must satisfy high > low."
                )
            cleaned[name] = [low, high]

        return ParameterTuple(*[cleaned[name] for name in REQUIRED_PARAMETER_NAMES])

    @staticmethod
    def _condition_ranges_tuple(ranges: Dict[str, List[float]]) -> Conditions:
        return Conditions(*[ranges[name] for name in REQUIRED_CONDITION_NAMES])

    def estimate_parameters(
        self,
        request: EstimateDoeParametersRequest,
    ) -> EstimateDoeParametersResponse:
        model = self._create_model(request.model_spec)
        dtype = self._dtype_from_name(request.optimizer.dtype)
        ordered_labels = sorted(request.conditions.keys())

        conditions = {
            label: request.conditions[label].dict() for label in ordered_labels
        }
        measurements = {
            label: request.measurements[label].dict() for label in ordered_labels
        }

        parameter_ranges = self._parameter_ranges_from_model_spec(request.model_spec)
        initial = (
            self._parameter_tuple(request.initial_parameters)
            if request.initial_parameters is not None
            else None
        )

        try:
            losses, fitted_parameters, predictions = maximum_likelihood_estimate(
                model=model,
                conditions=conditions,
                data=measurements,
                parameter_ranges=parameter_ranges,
                initial=initial,
                iterations=request.optimizer.iterations,
                rtol=request.optimizer.rtol,
                dtype=dtype,
            )
        except ToolExecutionError:
            raise
        except Exception as exc:
            raise ToolExecutionError(
                code="execution_failed",
                message="Failed to estimate model parameters.",
                details={"type": type(exc).__name__},
            ) from exc

        loss_trace = [float(v) for v in np.asarray(losses, dtype=float).tolist()]
        _ensure_finite_values("loss_trace", loss_trace)

        parameters = {
            name: float(getattr(fitted_parameters, name))
            for name in REQUIRED_PARAMETER_NAMES
        }
        _ensure_finite_values("parameters", parameters.values())

        prediction_payload: Dict[str, List[float]] = {}
        for label in ordered_labels:
            series = np.asarray(predictions[label], dtype=float).tolist()
            if not isinstance(series, list) or not series:
                raise ToolExecutionError(
                    code="numeric_instability",
                    message="Prediction output has an unexpected shape.",
                    details={"label": label},
                )
            series_values = [float(v) for v in series]
            _ensure_finite_values(f"predictions.{label}", series_values)
            prediction_payload[label] = series_values

        metadata = RunMetadata(
            model_identifier=DYNAMIC_MODEL_IDENTIFIER,
            model_version=self.model_version,
            solver={
                "id": "optax.lbfgs",
                "configuration": {
                    "iterations": request.optimizer.iterations,
                    "rtol": request.optimizer.rtol,
                    "dtype": request.optimizer.dtype,
                },
            },
            units_map=DEFAULT_UNITS_MAP,
            warnings=[],
            diagnostics={
                "num_experiments": len(ordered_labels),
                "num_timestamps": {
                    label: len(request.measurements[label].timestamps)
                    for label in ordered_labels
                },
            },
            deterministic=True,
            seed=None,
        )

        return EstimateDoeParametersResponse(
            contract_version=request.contract_version,
            parameters=parameters,
            loss_trace=loss_trace,
            predictions=prediction_payload,
            metadata=metadata,
        )

    def propose_experiments(
        self,
        request: ProposeDoeExperimentsRequest,
    ) -> ProposeDoeExperimentsResponse:
        # Slightly adapted version from https://github.com/mborisyak/doe/README.md
        model = self._create_model(request.model_spec)
        dtype = jnp.float32
        ordered_labels = sorted(request.history.conditions.keys())

        condition_ranges = self._condition_ranges_tuple(request.condition_ranges)
        parameter_ranges = self._parameter_ranges_from_model_spec(request.model_spec)
        fisher = Fisher(
            model,
            condition_ranges=condition_ranges,
            parameter_ranges=parameter_ranges,
            timestamps=jnp.array(request.proposal_config.timestamps, dtype=dtype),
            iterations=request.proposal_config.iterations,
            regularization=request.proposal_config.regularization,
            criterion=request.proposal_config.criterion,
        )

        # encode past experiments
        controls = jnp.stack(
            [
                fisher.encode_conditions(
                    self._condition_tuple(request.history.conditions[label])
                )
                for label in ordered_labels
            ],
            axis=0,
        )
        history_timestamps = jnp.array(
            [request.history.timestamps[label] for label in ordered_labels],
            dtype=dtype,
        )
        parameters = self._parameter_tuple(request.parameters)
        key = jax.random.PRNGKey(request.proposal_config.seed)

        # propose n new experiments
        try:
            loss_trace_raw, encoded_raw = fisher.propose(
                key=key,
                n=request.proposal_config.n_proposals,
                controls=controls,
                timestamps=history_timestamps,
                parameters=parameters,
            )
        except ToolExecutionError:
            raise
        except Exception as exc:
            raise ToolExecutionError(
                code="execution_failed",
                message="Failed to propose new experiments.",
                details={"type": type(exc).__name__},
            ) from exc

        loss_trace = [
            float(v) for v in np.asarray(loss_trace_raw, dtype=float).tolist()
        ]
        _ensure_finite_values("loss_trace", loss_trace)

        # decode back to physical units
        encoded_np = np.asarray(encoded_raw, dtype=float)
        encoded_proposals = [[float(v) for v in row] for row in encoded_np.tolist()]
        for idx, row in enumerate(encoded_proposals):
            _ensure_finite_values(f"encoded_proposals[{idx}]", row)

        proposed_conditions: List[Condition] = []
        for row in encoded_raw:
            decoded = fisher.decode_conditions(row)
            as_dict = {
                name: float(getattr(decoded, name)) for name in REQUIRED_CONDITION_NAMES
            }
            _ensure_finite_values("proposed_conditions", as_dict.values())

            for field_name in REQUIRED_CONDITION_NAMES:
                low, high = request.condition_ranges[field_name]
                value = as_dict[field_name]
                if value < (low - 1.0e-8) or value > (high + 1.0e-8):
                    raise ToolExecutionError(
                        code="numeric_instability",
                        message="Decoded proposal is outside configured condition ranges.",
                        details={
                            "field": field_name,
                            "value": value,
                            "low": low,
                            "high": high,
                        },
                    )

            proposed_conditions.append(Condition.parse_obj(as_dict))

        metadata = RunMetadata(
            model_identifier=DYNAMIC_MODEL_IDENTIFIER,
            model_version=self.model_version,
            solver={
                "id": "fisher.armijo",
                "configuration": {
                    "criterion": request.proposal_config.criterion,
                    "iterations": request.proposal_config.iterations,
                    "regularization": request.proposal_config.regularization,
                },
            },
            units_map=DEFAULT_UNITS_MAP,
            warnings=[],
            diagnostics={
                "history_experiments": len(ordered_labels),
                "proposal_count": request.proposal_config.n_proposals,
            },
            deterministic=True,
            seed=request.proposal_config.seed,
        )

        return ProposeDoeExperimentsResponse(
            contract_version=request.contract_version,
            proposed_conditions=proposed_conditions,
            encoded_proposals=encoded_proposals,
            loss_trace=loss_trace,
            metadata=metadata,
        )
