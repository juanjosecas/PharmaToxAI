"""Internal evidence reports aligned with OECD principles; not certification."""
from pathlib import Path
import hashlib
import json


def assess_evidence(report):
    evidence = report.get("evidence", {})
    requirements = {
        "defined_endpoint": ("R01", ["endpoint_units", "experimental_protocol", "context_of_use"]),
        "unambiguous_algorithm": ("R02", ["algorithm_description", "preprocessing", "software_versions"]),
        "applicability_domain": ("R03", ["ad_reference", "ad_justification"]),
        "goodness_of_fit_validation": ("R04", ["split_strategy", "independence_evidence", "robustness"]),
        "mechanistic_interpretation": ("R05", ["mechanistic_evidence"]),
    }
    result = {}
    for key, (ref, fields) in requirements.items():
        missing = [f for f in fields if not evidence.get(f)]
        section = {"defined_endpoint": report.get("metadata", {}).get("endpoint"),
                   "unambiguous_algorithm": report.get("model"),
                   "applicability_domain": report.get("applicability_domain"),
                   "goodness_of_fit_validation": report.get("validation"),
                   "mechanistic_interpretation": evidence.get("mechanistic_evidence")}[key]
        if not section:
            missing.append("supporting_report_section")
        overlap = report.get("split", {}).get("overlap_count")
        if key == "goodness_of_fit_validation" and overlap:
            missing.append("overlapping_split_ids")
        result[key] = {"criterion_id": ref, "status": "missing_evidence" if missing else "review_required",
                       "missing": missing}
    return result


def artifact_manifest(directory):
    """Hash files without loading pickle/checkpoint contents."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError("Expected an artifact directory")
    result = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or any(parent.is_symlink() for parent in p.parents if parent != root):
            continue
        h = hashlib.sha256()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        result.append({"path": p.relative_to(root).as_posix(), "sha256": h.hexdigest(), "bytes": p.stat().st_size})
    return result


def generate_qprf_report(*, model_id, qmrf_reference, substance_id, smiles,
                         endpoint, prediction, units=None, ad=None, uncertainty=None,
                         analogues=None, context_of_use=None, expert_review=None):
    from pharmatoxai.generate_qmrf import _json_safe
    report = dict(report_type="QPRF", schema_version="1.0", model_id=model_id,
                  qmrf_reference=qmrf_reference, substance_id=substance_id,
                  smiles=smiles, endpoint=endpoint, prediction=prediction, units=units,
                  applicability_domain=ad, uncertainty=uncertainty, analogues=analogues,
                  context_of_use=context_of_use, expert_review=expert_review)
    report = _json_safe(report)
    report["missing_evidence"] = [k for k,v in report.items() if v is None or v == "" or v == [] or v == {}]
    report["status"] = "review_required"
    return report


def generate_qrrf_report(predictions, *, integration_method=None, integrated_result=None,
                         justification=None, expert_review=None):
    from pharmatoxai.generate_qmrf import _json_safe
    predictions = list(predictions)
    if len(predictions) < 2 or any(p.get("report_type") != "QPRF" for p in predictions):
        raise ValueError("At least two QPRF reports required")
    for field in ("substance_id", "endpoint", "units", "context_of_use"):
        if any(p.get(field) != predictions[0].get(field) for p in predictions):
            raise ValueError(f"Inconsistent {field}")
    return _json_safe(dict(report_type="QRRF", schema_version="1.0", predictions=predictions,
                           integration_method=integration_method, integrated_result=integrated_result,
                           justification=justification, expert_review=expert_review,
                           status="review_required"))


def report_lines(data):
    yield "Internal evidence report — not a regulatory acceptance decision"
    for key, value in data.items():
        yield key.replace("_", " ").upper()
        if isinstance(value, dict):
            for k, v in value.items():
                yield f"{k}: " + (json.dumps(v, ensure_ascii=False, allow_nan=False) if v is not None else "Not reported")
        else:
            yield json.dumps(value, ensure_ascii=False, allow_nan=False) if value is not None else "Not reported"
