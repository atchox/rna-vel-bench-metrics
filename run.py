#!/usr/bin/env python3

import os
import json
import argparse
import anndata as ad
import numpy as np
import scanpy as sc

from pathlib import Path


def cos(u, v):
    du = np.linalg.norm(u)
    dv = np.linalg.norm(v)
    return np.nan if du == 0 or dv == 0 else float(u @ v / (du * dv))


def cbdir(
    adata: ad.AnnData,
    out_path: Path,
    basis: str = "umap",
    cluster_key: str = "cluster",
    edges_key: str = "cbdir_edges",
    conn_key: str = "connectivities",
) -> None:
    X = np.asarray(adata.obsm[f"X_{basis}"])
    V = np.asarray(adata.obsm[f"velocity_{basis}"])
    cl = adata.obs[cluster_key].astype(str).to_numpy()
    edges = [tuple(e) for e in adata.uns[edges_key]]

    G = adata.obsp[conn_key].tocsr()

    edge_score = {}
    edge_n = {}

    for A, B in edges:
        A_idx = np.where(cl == A)[0]
        B_mask = cl == B

        if A_idx.size == 0 or not np.any(B_mask):
            edge_score[(A, B)] = np.nan
            edge_n[(A, B)] = 0
            continue

        # identify boundary nodes in A that have at least one neighbour belonging to B
        # if none exist, mark the edge as invalid
        GA = G[A_idx]
        boundary = []
        for i, c in enumerate(A_idx):
            nbrs = GA[i].indices
            if np.any(B_mask[nbrs]):
                boundary.append(c)
        boundary = np.array(boundary, dtype=int)
        if boundary.size == 0:
            edge_score[(A, B)] = np.nan
            edge_n[(A, B)] = 0
            continue

        # for each boundary node, compute the mean cosine similarity between
        # its velocity vector and displacement vectors to neighbouring nodes in B
        vals = []
        for c in boundary:
            nbrs = G[c].indices
            nbB = nbrs[B_mask[nbrs]]
            if nbB.size == 0:
                continue
            disp = X[nbB] - X[c]
            cs = [cos(V[c], d) for d in disp]
            cs = [x for x in cs if not np.isnan(x)]
            if cs:
                vals.append(float(np.mean(cs)))

        edge_score[(A, B)] = float(np.nanmean(vals)) if vals else np.nan
        edge_n[(A, B)] = int(len(vals))

    # weighted overall
    w = np.array([edge_n[e] for e in edge_score], float)
    s = np.array([edge_score[e] for e in edge_score], float)
    ok = (~np.isnan(s)) & (w > 0)
    overall = float((s[ok] * w[ok]).sum() / w[ok].sum()) if np.any(ok) else np.nan

    with open(out_path, "w") as f:
        json.dump(
            {
                "overall": overall,
                "edges": {
                    f"{a}->{b}": {
                        "score": edge_score[(a, b)],
                        "n": edge_n[(a, b)],
                    }
                    for (a, b) in edge_score
                },
            },
            f,
            indent=2,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=Path,
        help="output directory to store metric file",
        default=os.getcwd(),
    )
    parser.add_argument("--name", type=str, help="name of dataset", required=True)
    parser.add_argument(
        "--method.h5ad",
        dest="method_h5ad",
        type=Path,
        help="method h5ad path",
        required=True,
    )
    args = parser.parse_args()

    metric_name: str = args.output_dir.parent.name

    a = sc.read_h5ad(args.method_h5ad)
    basis = "umap"
    if metric_name == "cbdir":
        cbdir(a, args.output_dir / f"{args.name}.metric.json", basis=basis)


if __name__ == "__main__":
    main()
