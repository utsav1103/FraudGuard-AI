"""Resolve the model and its provenance for monitoring and retraining."""

from dataclasses import dataclass
from pathlib import Path

from src.artifact_manager import load_json_artifact


@dataclass(frozen=True)
class SelectedModel:
    name: str
    path: Path
    sha256: str
    model_type: str
    dataset_sha256: str
    phase4_manifest_sha256: str
    reference_split: dict | None = None
    effective_after_step: int | None = None


def resolve_model(run):
    run = Path(run)
    selection_path = run / "selected_model.json"
    if selection_path.is_file():
        selection = load_json_artifact(selection_path)
        decision = load_json_artifact(run / "decision.json")
        promoted = decision["status"] == "promote_challenger"
        role = "retrained_challenger" if promoted else "incumbent"
        expected_hash = decision["challenger_sha256"] if promoted else decision["champion_sha256"]
        if selection["role"] != role or selection["sha256"] != expected_hash:
            raise ValueError("The model selection does not match its retraining decision.")
        reference = selection.get("reference_split")
        effective_after = selection.get("effective_after_step")
        if promoted:
            # Derive the reference for selections produced by the original Phase 8 code.
            start, end = decision["plan"]["evaluation"]
            counts = decision["evaluation_counts"]
            reference = {
                "start_step": start, "end_step": end,
                "rows": counts["fraud"] + counts["legitimate"], "fraud_count": counts["fraud"],
            }
            effective_after = decision["as_of_step"]
        return SelectedModel(
            name=selection.get("model_name", "retrained_xgboost" if promoted else decision["champion"]),
            path=(run / selection["model_path"]).resolve(),
            sha256=expected_hash,
            model_type=selection["model_type"],
            dataset_sha256=decision["dataset_sha256"],
            phase4_manifest_sha256=decision["phase4_manifest_sha256"],
            reference_split=reference,
            effective_after_step=effective_after,
        )

    manifest = load_json_artifact(run / "run_manifest.json")
    role = "challenger" if "challenger" in manifest else "champion"
    return SelectedModel(
        name=manifest[role], path=(run / f"{role}.joblib").resolve(),
        sha256=manifest[f"{role}_sha256"], model_type=manifest["preprocessing"]["model_type"],
        dataset_sha256=manifest["dataset_sha256"],
        phase4_manifest_sha256=manifest["phase4_manifest_sha256"],
    )
