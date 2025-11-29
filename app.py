from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import streamlit as st
import torch
import yaml

from graph_mapper.evaluation import generate_predictions
from graph_mapper.models import GraphSAGEEncoder


@st.cache_resource
def load_config(cfg_path: Path) -> dict:
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@st.cache_resource
def load_artifacts(
    graph_path: Path, metadata_path: Path, checkpoint_path: Path
) -> Tuple[torch.nn.Module, object, List[Dict]]:
    graph = torch.load(graph_path, map_location="cpu")
    with metadata_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})

    model = GraphSAGEEncoder(
        in_channels=graph.num_node_features,
        hidden_channels=model_cfg.get("hidden_channels", 256),
        out_channels=model_cfg.get("out_channels", 128),
        num_layers=model_cfg.get("num_layers", 3),
        dropout=model_cfg.get("dropout", 0.1),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, graph, metadata


def build_rx_candidates(metadata: Sequence[Dict], vocabs: Sequence[str]) -> torch.Tensor:
    rx_indices = [
        int(m["graph_index"])
        for m in metadata
        if m.get("vocab") in vocabs and "graph_index" in m
    ]
    if not rx_indices:
        raise RuntimeError("No RxNorm nodes found in metadata for candidate set.")
    return torch.tensor(sorted(rx_indices), dtype=torch.long)


def build_name_index(metadata: Sequence[Dict]) -> Dict[str, List[int]]:
    name_to_indices: Dict[str, List[int]] = {}
    for m in metadata:
        idx = m.get("graph_index")
        if idx is None:
            continue
        name = str(m.get("name") or "").strip().lower()
        if name:
            name_to_indices.setdefault(name, []).append(int(idx))
        for syn in m.get("synonyms", []) or []:
            syn_lower = str(syn).strip().lower()
            if syn_lower:
                name_to_indices.setdefault(syn_lower, []).append(int(idx))
    return name_to_indices


def find_query_indices(query: str, name_index: Dict[str, List[int]]) -> List[int]:
    q = query.strip().lower()
    if not q:
        return []
    exact = name_index.get(q, [])
    if exact:
        return exact
    # fallback: substring search
    hits: List[int] = []
    for name, indices in name_index.items():
        if q in name:
            hits.extend(indices)
    return hits


def main() -> None:
    st.set_page_config(page_title="Graph Mapper Inference", layout="wide")
    st.title("Graph Mapper Inference")

    cfg_path = Path("config.yaml")
    if not cfg_path.exists():
        st.error("config.yaml not found in inference_app/.")
        return
    cfg = load_config(cfg_path)
    paths = cfg.get("paths", {})
    inference_cfg = cfg.get("inference", {})

    graph_path = Path(paths["graph"]).resolve()
    metadata_path = Path(paths["metadata"]).resolve()
    checkpoint_path = Path(paths["checkpoint"]).resolve()
    top_k = int(inference_cfg.get("top_k", 10))
    rx_vocabs = inference_cfg.get("rxnorm_vocabs", ["RxNorm", "RxNorm Extension"])

    try:
        model, graph, metadata = load_artifacts(graph_path, metadata_path, checkpoint_path)
    except Exception as exc:  # pragma: no cover - UI path
        st.error(f"Failed to load artifacts: {exc}")
        return

    name_index = build_name_index(metadata)
    rx_candidates = build_rx_candidates(metadata, rx_vocabs)
    idx_to_meta = {int(m["graph_index"]): m for m in metadata if "graph_index" in m}

    st.sidebar.header("Paths")
    st.sidebar.write(f"Graph: `{graph_path}`")
    st.sidebar.write(f"Checkpoint: `{checkpoint_path}`")
    st.sidebar.write(f"Metadata: `{metadata_path}`")

    query = st.text_input("ชื่อยา/คำค้น (ไทย/อังกฤษ)", "")
    if st.button("ค้นหา") and query.strip():
        query_indices = find_query_indices(query, name_index)
        if not query_indices:
            st.warning("ไม่พบโหนดที่ตรงกับข้อความนี้")
            return
        test_pairs = [(qi, rx_candidates) for qi in query_indices]
        preds = generate_predictions(model, graph, test_pairs, top_k=top_k)

        for pred in preds:
            q_idx = pred["query"]
            q_meta = idx_to_meta.get(q_idx, {})
            st.subheader(f"ผลลัพธ์สำหรับ {q_meta.get('name', q_idx)} ({q_meta.get('vocab', '')})")
            cand_indices: torch.Tensor = pred["candidates"]
            scores: torch.Tensor = pred["scores"]
            for rank, (ci, score) in enumerate(zip(cand_indices.tolist(), scores.tolist()), start=1):
                meta = idx_to_meta.get(ci, {})
                st.write(
                    f"{rank}. {meta.get('name', ci)} "
                    f"({meta.get('vocab', '')} / code {meta.get('code', '')}) "
                    f"- score: {score:.4f}"
                )


if __name__ == "__main__":
    main()
