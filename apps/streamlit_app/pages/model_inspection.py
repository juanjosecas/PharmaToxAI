from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.inference_helpers import available_models, load_model_context, model_summary


REPO_ROOT = Path(__file__).resolve().parents[3]


def _safe_subdirectories(path: Path) -> list[Path]:
    try:
        return sorted(
            [item for item in path.iterdir() if item.is_dir()],
            key=lambda item: item.name.lower(),
        )
    except OSError:
        return []


def _folder_browser(start_dir: Path) -> str | None:
    if "model_inspection_current_dir" not in st.session_state:
        st.session_state["model_inspection_current_dir"] = str(start_dir.resolve())
    if "model_inspection_selected_dir" not in st.session_state:
        st.session_state["model_inspection_selected_dir"] = None

    current_dir = Path(st.session_state["model_inspection_current_dir"]).expanduser()
    if not current_dir.exists() or not current_dir.is_dir():
        current_dir = start_dir.resolve()
        st.session_state["model_inspection_current_dir"] = str(current_dir)

    st.write("Start from any local location, then navigate to the model folder.")
    shortcut = st.radio(
        "Location",
        ["Current", "Home", "Filesystem root", "Repository"],
        horizontal=True,
        index=0,
    )
    shortcut_paths = {
        "Home": Path.home(),
        "Filesystem root": Path("/"),
        "Repository": REPO_ROOT,
    }
    if shortcut != "Current" and st.button("Open location"):
        st.session_state["model_inspection_current_dir"] = str(shortcut_paths[shortcut].resolve())
        st.rerun()

    jump_path = st.text_input(
        "Jump to folder",
        value="",
        placeholder="/absolute/path/to/model_folder",
    )
    if st.button("Open typed folder"):
        candidate = Path(jump_path).expanduser()
        if candidate.exists() and candidate.is_dir():
            st.session_state["model_inspection_current_dir"] = str(candidate.resolve())
            st.rerun()
        else:
            st.warning("That folder does not exist or is not readable.")

    st.caption(f"Current folder: {current_dir}")

    subdirectories = _safe_subdirectories(current_dir)
    folder_options = ["[this folder]"] + [folder.name for folder in subdirectories]
    selected_name = st.selectbox("Choose folder", folder_options)
    selected_dir = current_dir if selected_name == "[this folder]" else current_dir / selected_name

    col_up, col_open, col_use = st.columns(3)
    if col_up.button("Parent folder", use_container_width=True):
        parent = current_dir.parent
        st.session_state["model_inspection_current_dir"] = str(parent)
        st.rerun()

    if col_open.button("Open selected", use_container_width=True):
        if selected_dir.is_dir():
            st.session_state["model_inspection_current_dir"] = str(selected_dir.resolve())
            st.rerun()

    if col_use.button("Use selected folder", type="primary", use_container_width=True):
        st.session_state["model_inspection_selected_dir"] = str(selected_dir.resolve())

    return st.session_state["model_inspection_selected_dir"]


st.set_page_config(page_title="Model Inspection", layout="wide")
st.title("Model Inspection")

models_df = available_models("models")
model_path = None

if not models_df.empty:
    st.subheader("Saved Models")
    st.dataframe(
        models_df[
            [
                "model_name",
                "task_type",
                "model_type",
                "n_features",
                "n_train_samples",
                "n_test_samples",
                "timestamp",
                "path",
            ]
        ],
        use_container_width=True,
    )
    selected_label = st.selectbox("Quick select detected model", models_df["display_name"].tolist())
    if st.button("Use detected model"):
        model_path = models_df.loc[
            models_df["display_name"] == selected_label,
            "path",
        ].iloc[0]
        st.session_state["model_inspection_selected_dir"] = model_path
else:
    st.caption("No saved models were found under ./models.")

st.subheader("Folder Browser")
browser_path = _folder_browser(Path.home())
model_path = browser_path or model_path

if not model_path:
    st.info("Choose a saved model or use the folder browser to select a model directory.")
    st.stop()

try:
    metadata = model_summary(model_path)
    context = load_model_context(model_path)
    loaded = context["loaded"]

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Task", str(context["task_type"]))
    col_b.metric("Features", len(context["feature_names"]))
    col_c.metric("Train rows", metadata.get("n_train_samples", "NA"))
    col_d.metric("Test rows", metadata.get("n_test_samples", "NA"))

    st.subheader("Metadata")
    st.json(metadata)

    st.subheader("Feature Names")
    features_df = pd.DataFrame({"feature": context["feature_names"]})
    st.dataframe(features_df, use_container_width=True)

    if "metrics" in loaded:
        st.subheader("Saved Metrics")
        metrics = loaded["metrics"]
        if isinstance(metrics, dict):
            st.dataframe(
                pd.DataFrame(
                    [{"metric": key, "value": value} for key, value in metrics.items()]
                ),
                use_container_width=True,
            )
        else:
            st.code(json.dumps(metrics, default=str, indent=2))

    if "X_train" in loaded:
        with st.expander("Training feature preview"):
            st.dataframe(loaded["X_train"].head(20), use_container_width=True)

    if "ad_thresholds" in loaded:
        st.subheader("Saved AD Thresholds")
        st.json(loaded["ad_thresholds"])

except Exception as exc:
    st.error(str(exc))
