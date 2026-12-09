# -*- coding: utf-8 -*-
"""Build a CIFAR-100 question hierarchy from CLIP text embeddings.

This module is independent of external taxonomies. It encodes the 100 CIFAR-100
fine-label names with a fixed pretrained CLIP text encoder, then applies average-linkage
agglomerative clustering to cosine distances. The resulting binary hierarchy is used
as an alternative question structure for MUCAL.

The first successful run downloads the Hugging Face model and caches the resulting
100 text embeddings beside the CIFAR-100 data. Later runs reuse the embedding cache.
"""
from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist

DEFAULT_MODEL_NAME = "D:\clip-vit-base-patch32"
CACHE_VERSION = 1


def _resolve_meta_path(data_dir: str | Path) -> Path:
    """Find the CIFAR-100 `meta` pickle under common data-dir layouts."""
    root = Path(data_dir).expanduser()
    candidates = [
        root / "cifar-100-python" / "meta",
        root / "meta",
        root / "cifar100" / "cifar-100-python" / "meta",
        Path("script/data/cifar100/cifar-100-python/meta"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = "\n".join(f"  - {p.resolve()}" for p in candidates)
    raise FileNotFoundError(
        "Could not find CIFAR-100 metadata file `meta`. Checked:\n" + searched
    )


def _load_fine_label_names(data_dir: str | Path) -> List[str]:
    meta_path = _resolve_meta_path(data_dir)
    with meta_path.open("rb") as f:
        meta = pickle.load(f, encoding="bytes")
    raw_names = meta.get(b"fine_label_names")
    if raw_names is None:
        raw_names = meta.get("fine_label_names")
    if not raw_names:
        raise ValueError(f"No fine_label_names found in {meta_path}")
    names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in raw_names]
    if len(names) != 100:
        raise ValueError(f"Expected 100 CIFAR-100 fine labels, got {len(names)} in {meta_path}")
    return names


def _encode_with_clip(class_names: List[str], model_name: str, batch_size: int = 32) -> np.ndarray:
    """Encode category names using a pretrained CLIP text encoder."""
    try:
        import torch
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    except ImportError as exc:
        raise ImportError(
            "The embedding hierarchy requires Hugging Face Transformers. Install it with:\n"
            "  python -m pip install transformers\n"
            "SciPy and PyTorch are also required. The CLIP model is downloaded on first run."
        ) from exc

    # A short image-domain prompt helps align labels with CIFAR-100's visual categories.
    prompts = [f"a photo of a {name.replace('_', ' ')}." for name in class_names]
    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    model = CLIPTextModelWithProjection.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    batches = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            inputs = tokenizer(
                prompts[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            outputs = model(**inputs)
            features = outputs.text_embeds
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            batches.append(features.cpu().numpy().astype(np.float32))
    embeddings = np.concatenate(batches, axis=0)
    if embeddings.shape[0] != len(class_names) or not np.isfinite(embeddings).all():
        raise RuntimeError(f"Invalid CLIP embeddings shape/content: {embeddings.shape}")
    return embeddings


def _load_or_create_embeddings(
    class_names: List[str], data_dir: str | Path, model_name: str = DEFAULT_MODEL_NAME
) -> Tuple[np.ndarray, Path]:
    output_dir = Path(data_dir).expanduser()
    if not output_dir.exists():
        # Metadata might have been found via fallback; keep outputs beside that metadata.
        output_dir = _resolve_meta_path(data_dir).parent.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "cifar100_clip_text_embeddings.npz"

    if cache_path.is_file():
        try:
            cached = np.load(cache_path, allow_pickle=False)
            cached_names = cached["class_names"].astype(str).tolist()
            cached_model = str(cached["model_name"].item())
            cached_version = int(cached["cache_version"].item())
            embeddings = cached["embeddings"].astype(np.float32)
            if (cached_names == class_names and cached_model == model_name
                    and cached_version == CACHE_VERSION
                    and embeddings.shape[0] == len(class_names)):
                return embeddings, cache_path
        except Exception:
            # An invalid/stale cache is safely regenerated below.
            pass

    embeddings = _encode_with_clip(class_names, model_name)
    np.savez_compressed(
        cache_path,
        class_names=np.asarray(class_names, dtype=str),
        model_name=np.asarray(model_name),
        cache_version=np.asarray(CACHE_VERSION),
        embeddings=embeddings,
    )
    return embeddings, cache_path


def build_embedding_hierarchy(
    class_names: List[str],
    embeddings: np.ndarray,
    output_dir: str | Path,
    model_name: str = DEFAULT_MODEL_NAME,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build and export a binary hierarchy; return Q, costs, discounts.

    Query rows contain all 100 atomic leaves plus all non-root internal clusters.
    The all-class root query is omitted because it gives no discriminative feedback.
    Depth is the number of edges from the root. Cost is depth + 1. Discounts follow
    the existing linear-depth rule used in questions.py.
    """
    if len(class_names) < 2:
        raise ValueError("At least two classes are required to build a hierarchy")
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(class_names):
        raise ValueError(
            f"Embedding shape {embeddings.shape} does not match {len(class_names)} class names"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values")

    # Average-linkage clustering over cosine distances gives a deterministic binary
    # hierarchy for a fixed embedding matrix and SciPy version.
    condensed_distances = pdist(embeddings, metric="cosine")
    if not np.isfinite(condensed_distances).all():
        raise ValueError("Cosine distance matrix contains non-finite values")
    Z = linkage(condensed_distances, method="average", optimal_ordering=True)

    n_classes = len(class_names)
    children: Dict[int, Tuple[int, int]] = {}
    merge_distance: Dict[int, float] = {i: 0.0 for i in range(n_classes)}
    for i, row in enumerate(Z):
        node_id = n_classes + i
        children[node_id] = (int(row[0]), int(row[1]))
        merge_distance[node_id] = float(row[2])
    root_id = n_classes + len(Z) - 1

    depths: Dict[int, int] = {root_id: 0}
    stack = [root_id]
    while stack:
        node_id = stack.pop()
        if node_id < n_classes:
            continue
        for child_id in children[node_id]:
            depths[child_id] = depths[node_id] + 1
            stack.append(child_id)

    coverage_cache: Dict[int, set[int]] = {}

    def get_coverage(node_id: int) -> set[int]:
        if node_id in coverage_cache:
            return coverage_cache[node_id]
        if node_id < n_classes:
            coverage = {node_id}
        else:
            left, right = children[node_id]
            coverage = get_coverage(left) | get_coverage(right)
        coverage_cache[node_id] = coverage
        return coverage

    for node_id in range(n_classes + len(Z)):
        get_coverage(node_id)

    max_depth = max(depths.values())

    def cost_for(node_id: int) -> float:
        return float(depths[node_id] + 1)

    def discount_for(node_id: int) -> float:
        if max_depth <= 0:
            return 1.0
        value = 1.0 - 0.9 * (depths[node_id] / max_depth)
        return float(max(0.1, min(1.0, value)))

    # The 100 atomic class questions are first, preserving CIFAR-100 label order.
    question_nodes = list(range(n_classes))
    # Add internal clusters from shallow to deep, excluding the root (all classes).
    internal_nodes = [node for node in children.keys() if node != root_id]
    internal_nodes.sort(key=lambda node: (depths[node], node))
    question_nodes.extend(internal_nodes)

    Q = np.zeros((len(question_nodes), n_classes), dtype=np.int32)
    costs = np.zeros(len(question_nodes), dtype=np.float32)
    discounts = np.zeros(len(question_nodes), dtype=np.float32)
    question_records = []

    def node_label(node_id: int) -> str:
        if node_id < n_classes:
            return class_names[node_id]
        members = sorted(coverage_cache[node_id])
        return f"cluster_{node_id}"

    for row_idx, node_id in enumerate(question_nodes):
        members = sorted(coverage_cache[node_id])
        Q[row_idx, members] = 1
        costs[row_idx] = cost_for(node_id)
        discounts[row_idx] = discount_for(node_id)
        question_records.append({
            "question_index": row_idx,
            "node_id": node_id,
            "node_type": "leaf" if node_id < n_classes else "cluster",
            "label": node_label(node_id),
            "depth": depths[node_id],
            "cost": float(costs[row_idx]),
            "discount": float(discounts[row_idx]),
            "coverage_count": len(members),
            "covered_classes": "|".join(class_names[i] for i in members),
            "is_root": False,
        })

    # Export node table, edge table, question table and reproducibility metadata.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    node_path = output_dir / "cifar100_embedding_hierarchy_nodes.csv"
    edge_path = output_dir / "cifar100_embedding_hierarchy_edges.csv"
    question_path = output_dir / "cifar100_embedding_questions.csv"
    summary_path = output_dir / "cifar100_embedding_hierarchy_summary.json"

    node_records = []
    for node_id in range(n_classes + len(Z)):
        members = sorted(coverage_cache[node_id])
        node_records.append({
            "node_id": node_id,
            "node_type": "leaf" if node_id < n_classes else "cluster",
            "label": class_names[node_id] if node_id < n_classes else f"cluster_{node_id}",
            "depth": depths[node_id],
            "cost": cost_for(node_id),
            "discount": discount_for(node_id),
            "coverage_count": len(members),
            "covered_classes": "|".join(class_names[i] for i in members),
            "is_root": node_id == root_id,
            "merge_distance": merge_distance.get(node_id, 0.0),
        })
    with node_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(node_records[0].keys()))
        writer.writeheader()
        writer.writerows(node_records)

    edge_records = []
    for parent_id, (left_id, right_id) in children.items():
        edge_records.append({"parent_id": parent_id, "child_id": left_id})
        edge_records.append({"parent_id": parent_id, "child_id": right_id})
    with edge_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["parent_id", "child_id"])
        writer.writeheader()
        writer.writerows(edge_records)

    with question_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(question_records[0].keys()))
        writer.writeheader()
        writer.writerows(question_records)

    summary = {
        "hierarchy_source": "CLIP text embeddings + average-linkage agglomerative clustering",
        "model_name": model_name,
        "distance_metric": "cosine",
        "linkage_method": "average",
        "n_classes": n_classes,
        "n_tree_nodes_including_root": n_classes + len(Z),
        "n_tree_edges": len(edge_records),
        "n_leaf_nodes": n_classes,
        "n_internal_nodes_including_root": len(Z),
        "n_questions_excluding_root": len(question_nodes),
        "root_node_id": root_id,
        "max_depth": int(max_depth),
        "mean_leaf_depth": float(np.mean([depths[i] for i in range(n_classes)])),
        "min_question_cost": float(np.min(costs)),
        "max_question_cost": float(np.max(costs)),
        "mean_question_cost": float(np.mean(costs)),
        "cost_rule": "cost = shortest_path_depth_from_root + 1",
        "discount_rule": "clip(1 - 0.9 * depth / max_depth, 0.1, 1.0)",
        "root_question_excluded": True,
        "outputs": {
            "nodes_csv": node_path.name,
            "edges_csv": edge_path.name,
            "questions_csv": question_path.name,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save a dendrogram image when matplotlib is available. The CSV files are the
    # authoritative machine-readable outputs; the plot is only a diagnostic view.
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(22, 9))
        dendrogram(Z, labels=class_names, leaf_rotation=90, leaf_font_size=7, ax=ax)
        ax.set_title("CIFAR-100 hierarchy from CLIP text embeddings")
        ax.set_ylabel("Cosine distance (average linkage)")
        fig.tight_layout()
        fig.savefig(output_dir / "cifar100_embedding_dendrogram.png", dpi=180)
        plt.close(fig)
    except Exception as exc:
        summary["dendrogram_warning"] = str(exc)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Invariants expected by the existing MUCAL question interface.
    if Q.shape != (len(costs), n_classes) or len(discounts) != len(costs):
        raise RuntimeError("Generated Q/costs/discounts have inconsistent shapes")
    if not np.all(Q.sum(axis=1) >= 1):
        raise RuntimeError("Generated a question with an empty class coverage set")
    if not np.all(Q.sum(axis=1) < n_classes):
        raise RuntimeError("Root/all-class question should have been excluded")

    return Q, costs, discounts


def cifar100_questions_embedding(data_dir: str | Path, model_name: str = DEFAULT_MODEL_NAME):
    """Public entry point compatible with the existing `Model` initializer."""
    class_names = _load_fine_label_names(data_dir)
    embeddings, cache_path = _load_or_create_embeddings(class_names, data_dir, model_name)
    output_dir = Path(data_dir).expanduser()
    if not output_dir.exists():
        output_dir = _resolve_meta_path(data_dir).parent.parent
    Q, costs, discounts = build_embedding_hierarchy(
        class_names, embeddings, output_dir, model_name=model_name
    )
    print(f"[embedding hierarchy] CLIP embedding cache: {cache_path}")
    print(f"[embedding hierarchy] Q shape={Q.shape}; cost range=({costs.min():.1f}, {costs.max():.1f})")
    print(f"[embedding hierarchy] summary: {output_dir / 'cifar100_embedding_hierarchy_summary.json'}")
    return Q, costs, discounts
