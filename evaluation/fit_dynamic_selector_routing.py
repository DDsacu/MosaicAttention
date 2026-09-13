"""Fit/evaluate regret fallback and marginal layer routing from GPU collections."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from evaluation.collect_dynamic_selector_routing import _mode
from evaluation.common import write_json_atomic
from sparse_vggt.dynamic_selector_routing import (
    choose_layer_budget_actions,
    fit_marginal_loss_calibrator,
    fit_scalar_ridge,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-json", type=Path, required=True)
    parser.add_argument("--meta-json", type=Path, required=True)
    parser.add_argument("--validation-json", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--max-budget-error-ppm", type=float, default=20.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _load(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not payload.get("samples"):
        raise ValueError(f"invalid or empty routing collection: {path}")
    return payload


def _check_compatible(payloads: tuple[dict[str, object], ...]) -> tuple[tuple[int, ...], tuple[float, ...]]:
    layers = tuple(int(value) for value in payloads[0]["layers"])
    deltas = tuple(float(value) for value in payloads[0]["budget_deltas"])
    for payload in payloads[1:]:
        if tuple(int(value) for value in payload["layers"]) != layers:
            raise ValueError("routing collections use different layers")
        if tuple(float(value) for value in payload["budget_deltas"]) != deltas:
            raise ValueError("routing collections use different action grids")
    return layers, deltas


def _total_reference_energy(sample: dict[str, object], layers: tuple[int, ...]) -> float:
    return sum(
        float(sample["per_layer"][str(layer)]["metrics"]["current"]["raw"]["ref_sq"])
        for layer in layers
    )


def _contribution(
    sample: dict[str, object], layer: int, mode: str, total_reference: float
) -> float:
    raw = sample["per_layer"][str(layer)]["metrics"][mode]["raw"]
    return float(raw["diff_sq"]) / max(total_reference, 1e-20)


def _aggregate_choices(
    samples: list[dict[str, object]],
    layers: tuple[int, ...],
    choices: list[dict[int, str]],
) -> dict[str, float]:
    diff_sq = 0.0
    ref_sq = 0.0
    for sample, sample_choice in zip(samples, choices):
        for layer in layers:
            raw = sample["per_layer"][str(layer)]["metrics"][sample_choice[layer]]["raw"]
            diff_sq += float(raw["diff_sq"])
            ref_sq += float(raw["ref_sq"])
    return {
        "global_sparse_output_relative_l2": math.sqrt(diff_sq / max(ref_sq, 1e-20)),
        "diff_sq": diff_sq,
        "ref_sq": ref_sq,
    }


def _fit_models(
    payload: dict[str, object], layers: tuple[int, ...], deltas: tuple[float, ...], ridge: float
):
    marginal = {}
    regret = {}
    zero_mode = _mode(0.0)
    for layer in layers:
        descriptors = []
        action_values = []
        targets = []
        regret_x = []
        regret_y = []
        for sample in payload["samples"]:
            entry = sample["per_layer"][str(layer)]
            descriptor = torch.tensor(entry["context_descriptor"], dtype=torch.float32)
            total_reference = _total_reference_energy(sample, layers)
            regret_x.append(descriptor)
            regret_y.append(
                _contribution(sample, layer, zero_mode, total_reference)
                - _contribution(sample, layer, "current", total_reference)
            )
            for delta in deltas:
                descriptors.append(descriptor)
                action_values.append(delta)
                targets.append(
                    _contribution(sample, layer, _mode(delta), total_reference)
                )
        marginal[layer] = fit_marginal_loss_calibrator(
            torch.stack(descriptors),
            torch.tensor(action_values),
            torch.tensor(targets),
            ridge=ridge,
        )
        regret[layer] = fit_scalar_ridge(
            torch.stack(regret_x), torch.tensor(regret_y), ridge=ridge
        )
    return marginal, regret


def _freeze_regret_thresholds(
    payload: dict[str, object], layers: tuple[int, ...], regret_models
) -> dict[int, float]:
    thresholds = {}
    zero_mode = _mode(0.0)
    for layer in layers:
        predictions = [
            float(
                regret_models[layer].predict(
                    torch.tensor(sample["per_layer"][str(layer)]["context_descriptor"])
                )
            )
            for sample in payload["samples"]
        ]
        ordered = sorted(set(predictions))
        # Keep the serialized policy JSON strictly finite.  Values immediately
        # outside the observed prediction range represent the same "always
        # Current" / "always Conditional" policies as +/-inf without causing
        # write_json_atomic(..., allow_nan=False) to fail after a long GPU run.
        span = max(abs(ordered[0]), abs(ordered[-1]), ordered[-1] - ordered[0], 1.0)
        margin = span * 1e-6
        candidates = [ordered[0] - margin, ordered[-1] + margin]
        candidates.extend((left + right) * 0.5 for left, right in zip(ordered, ordered[1:]))
        best = None
        for threshold in candidates:
            choices = [
                {layer: zero_mode if prediction <= threshold else "current"}
                for prediction in predictions
            ]
            # Evaluate this layer only; ref energy is identical between modes.
            diff = ref = 0.0
            for sample, choice in zip(payload["samples"], choices):
                raw = sample["per_layer"][str(layer)]["metrics"][choice[layer]]["raw"]
                diff += float(raw["diff_sq"])
                ref += float(raw["ref_sq"])
            value = math.sqrt(diff / max(ref, 1e-20))
            candidate = (value, threshold)
            if best is None or candidate < best:
                best = candidate
        assert best is not None
        thresholds[layer] = best[1]
    return thresholds


def _evaluate(
    payload: dict[str, object],
    layers: tuple[int, ...],
    deltas: tuple[float, ...],
    marginal_models,
    regret_models,
    regret_thresholds: dict[int, float],
    *,
    max_budget_error_ppm: float,
) -> dict[str, object]:
    current_choices = []
    baseline_choices = []
    regret_choices = []
    routed_choices = []
    teacher_choices = []
    route_rows = []
    zero_index = deltas.index(0.0)
    zero_mode = _mode(0.0)
    for sample in payload["samples"]:
        current_choices.append({layer: "current" for layer in layers})
        baseline_choices.append({layer: zero_mode for layer in layers})
        regret_choice = {}
        predicted_losses = torch.empty(len(layers), len(deltas))
        observed_losses = torch.empty_like(predicted_losses)
        candidate_budgets = torch.empty_like(predicted_losses, dtype=torch.int64)
        reference_total = 0
        total_reference = _total_reference_energy(sample, layers)
        for layer_index, layer in enumerate(layers):
            entry = sample["per_layer"][str(layer)]
            descriptor = torch.tensor(entry["context_descriptor"], dtype=torch.float32)
            predicted_regret = float(regret_models[layer].predict(descriptor))
            regret_choice[layer] = (
                zero_mode if predicted_regret <= regret_thresholds[layer] else "current"
            )
            for action_index, delta in enumerate(deltas):
                predicted_losses[layer_index, action_index] = marginal_models[layer].predict(
                    descriptor.unsqueeze(0), torch.tensor([delta])
                )[0]
                mode = _mode(delta)
                observed_losses[layer_index, action_index] = _contribution(
                    sample, layer, mode, total_reference
                )
                candidate_budgets[layer_index, action_index] = int(
                    entry["matches"][mode]["selected_effective_pairs"]
                )
            reference_total += int(entry["reference_effective_pairs"])
        regret_choices.append(regret_choice)
        max_error = max(0, math.ceil(reference_total * max_budget_error_ppm * 1e-6))
        route_index, route_report = choose_layer_budget_actions(
            predicted_losses,
            candidate_budgets=candidate_budgets,
            reference_total=reference_total,
            max_total_error=max_error,
        )
        teacher_index, teacher_report = choose_layer_budget_actions(
            observed_losses,
            candidate_budgets=candidate_budgets,
            reference_total=reference_total,
            max_total_error=max_error,
        )
        routed_choices.append(
            {layer: _mode(deltas[action]) for layer, action in zip(layers, route_index)}
        )
        teacher_choices.append(
            {layer: _mode(deltas[action]) for layer, action in zip(layers, teacher_index)}
        )
        route_rows.append(
            {
                "category": sample["category"],
                "reference_total_effective_pairs": reference_total,
                "route_actions": {str(layer): deltas[action] for layer, action in zip(layers, route_index)},
                "teacher_actions": {str(layer): deltas[action] for layer, action in zip(layers, teacher_index)},
                "route_budget": route_report,
                "teacher_budget": teacher_report,
            }
        )
    return {
        "current_dual": _aggregate_choices(payload["samples"], layers, current_choices),
        "fixed_conditional": _aggregate_choices(payload["samples"], layers, baseline_choices),
        "regret_fallback": _aggregate_choices(payload["samples"], layers, regret_choices),
        "predicted_marginal_router": _aggregate_choices(payload["samples"], layers, routed_choices),
        "teacher_action_oracle": _aggregate_choices(payload["samples"], layers, teacher_choices),
        "samples": route_rows,
        "zero_action_index": zero_index,
    }


def main() -> None:
    args = parse_args()
    fit = _load(args.fit_json)
    meta = _load(args.meta_json)
    validation = _load(args.validation_json)
    layers, deltas = _check_compatible((fit, meta, validation))
    marginal, regret = _fit_models(fit, layers, deltas, args.ridge)
    thresholds = _freeze_regret_thresholds(meta, layers, regret)
    result = _evaluate(
        validation,
        layers,
        deltas,
        marginal,
        regret,
        thresholds,
        max_budget_error_ppm=args.max_budget_error_ppm,
    )
    payload = {
        "schema_version": 1,
        "experiment": "Teacher marginal layer router and regret-aware fallback",
        "diagnostic_only": True,
        "fit_json": str(args.fit_json.resolve()),
        "meta_json": str(args.meta_json.resolve()),
        "validation_json": str(args.validation_json.resolve()),
        "layers": layers,
        "budget_deltas": deltas,
        "max_budget_error_ppm": args.max_budget_error_ppm,
        "regret_thresholds": {str(layer): value for layer, value in thresholds.items()},
        "marginal_models": {str(layer): model.metadata() for layer, model in marginal.items()},
        "regret_models": {str(layer): model.metadata() for layer, model in regret.items()},
        "validation": result,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
