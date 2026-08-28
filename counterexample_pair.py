"""Find two CUB images the dense CBM classifies differently but hands the SAME
explanation -- so each is a counterexample to the other's explanation.

Concept values must be GROUND TRUTH here, not probe outputs: with a backbone
every concept column takes a distinct value on all 5794 test images, so no two
real images agree exactly on any concept set and no real-image counterexample
can exist. CUB's ground-truth concepts are class-level majority votes, giving
200 distinct binary rows -- exact agreement is routine.

The pair is fully SYMMETRIC: the heuristic returns the same E for both, and
they carry the same values on it. Neither is privileged; each witnesses the
other's explanation being unsound.

C* is the unbounded box by default (--box logit): the standard CBM setting,
where no simplex applies and groups play no role. --box prob certifies
against [0,1] plus a simplex per attribute group instead.

TopK-Prod is the default heuristic. TopK-Act is degenerate on this data --
ground-truth concepts are one-hot per group, so ranking by raw c means
ordering ~28 tied 1.0s and the selected set is decided by sort tie-breaking
rather than anything semantic.

Usage:
    uv run python counterexample_pair.py [--box logit|prob] [--heuristic prod|wei|act]
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from ccbm.cdf import DENSE_LAM, fit_cache_path, load_or_fit
from ccbm.data import DATASETS
from ccbm.heuristics import topk_activation, topk_product, topk_weight
from ccbm.oracle import oracle
import kstar_cdf_linear as q1

K_MAX = 40  # no practitioner reads a 40-concept "explanation"

_RANKERS = {
    "prod": lambda c, w: topk_product(c, w, c.shape[0]),
    "wei": lambda c, w: topk_weight(w, c.shape[0]),
    "act": lambda c, w: topk_activation(c, c.shape[0]),
}


def _ranking(kind: str, c: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Full concept ranking for one instance, best first."""
    if kind == "prod":
        return np.argsort(-np.abs(c * w))
    if kind == "wei":
        return np.argsort(-np.abs(w))
    return np.argsort(-c)


def find_pairs(C, y_hat, rankings, k_max=K_MAX):
    """(k, i, j, E) for every k and every pair of distinct rows that get the
    SAME top-k explanation, agree on its values, and are classified
    differently. Bucketing by E makes this a dict lookup rather than an
    all-pairs scan."""
    hits = []
    for k in range(1, k_max + 1):
        buckets = defaultdict(list)
        for i, order in enumerate(rankings):
            buckets[frozenset(order[:k].tolist())].append(i)
        for E, members in buckets.items():
            idx = np.array(sorted(E))
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    i, j = members[a], members[b]
                    if y_hat[i] == y_hat[j]:
                        continue
                    if np.array_equal(C[i, idx], C[j, idx]):
                        hits.append((k, i, j, idx))
    return hits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--box", choices=["logit", "prob"], default="logit")
    parser.add_argument("--heuristic", choices=list(_RANKERS), default="prod")
    args = parser.parse_args()

    C_tr, y_tr, _C_va, _y_va, C_te, y_te, real_groups = q1.load_split("cub")
    W, b = load_or_fit("dense", C_tr, y_tr, DENSE_LAM,
                       fit_cache_path("linear", "cub", "gt", "dense"))
    data = DATASETS["cub"][0](DATASETS["cub"][1])
    attr, classes = data.attribute_names, data.class_names
    test_paths = [p for p, s in zip(data.image_paths, data.split) if s == 2]

    # CUB concepts are class-level, so the 5794 test rows collapse to ~200
    # distinct vectors. Keep one representative image per distinct row.
    _rows, first = np.unique(C_te, axis=0, return_index=True)
    C, y_true = C_te[first], y_te[first]
    y_hat = np.argmax(C @ W.T + b, axis=1)
    k_dim = C.shape[1]
    print(f"{len(first)} distinct concept rows; dense CBM correct on "
          f"{int((y_hat == y_true).sum())} of them")

    rankings = [_ranking(args.heuristic, C[i], W[y_hat[i]]) for i in range(len(C))]
    hits = find_pairs(C, y_hat, rankings)
    if not hits:
        raise SystemExit(f"no symmetric pair found for --heuristic {args.heuristic}")

    # Strongest example: the largest explanation that still fails, preferring a
    # pair the model gets RIGHT on both sides so the figure isn't muddied by a
    # misclassification.
    k, i, j, E = max(hits, key=lambda h: (h[0], y_hat[h[1]] == y_true[h[1]]
                                          and y_hat[h[2]] == y_true[h[2]]))
    ks = sorted({h[0] for h in hits if h[1] == i and h[2] == j})
    y_i, y_j = int(y_hat[i]), int(y_hat[j])

    if args.box == "logit":
        l, u, groups = np.full(k_dim, -np.inf), np.full(k_dim, np.inf), []
    else:
        l, u, groups = np.zeros(k_dim), np.ones(k_dim), real_groups

    print(f"\n{len(hits)} (k, pair) hits; showing k={k} (this pair also fails at k={ks})")
    for tag, idx_, y_ in (("A", i, y_i), ("B", j, y_j)):
        print(f"\n  image {tag}: {test_paths[first[idx_]]}")
        print(f"    predicted {classes[y_]}  (true {classes[int(y_true[idx_])]})")

    print(f"\n  shared explanation E ({len(E)} concepts), identical values on both:")
    for t in E:
        print(f"    c[{t:3d}] = {C[i, t]:.0f}   {attr[t]:55s} "
              f"w[{classes[y_i][:22]:22s}]={W[y_i, t]:+.4f}  "
              f"w[{classes[y_j][:22]:22s}]={W[y_j, t]:+.4f}")

    inside_i, inside_j = C[i, E] @ W[y_i, E], C[i, E] @ W[y_j, E]
    out = np.setdiff1d(np.arange(k_dim), E)
    print(f"\n  logit for {classes[y_i]} / {classes[y_j]}:")
    print(f"    from E        : {inside_i:+.4f} / {inside_j:+.4f}   (identical inputs)")
    print(f"    from outside E: {C[i, out] @ W[y_i, out]:+.4f} / {C[i, out] @ W[y_j, out]:+.4f}"
          f"   (image A)")
    print(f"                    {C[j, out] @ W[y_i, out]:+.4f} / {C[j, out] @ W[y_j, out]:+.4f}"
          f"   (image B)")
    print(f"    bias          : {b[y_i]:+.4f} / {b[y_j]:+.4f}")

    # The certified statement, and a self-check: each instance is an explicit
    # witness against the other's explanation, so both MUST come back False.
    print(f"\n  oracle, C* = {args.box} ({len(groups)} groups):")
    for tag, idx_, y_ in (("A", i, y_i), ("B", j, y_j)):
        r = oracle(set(E.tolist()), W, b, y_, C[idx_], l, u, groups)
        print(f"    E is a weak CAXp for {tag}: {r.is_weak_caxp}   "
              f"worst margin {r.worst_margin:+.4f}   "
              f"violated by {classes[r.violating_class] if r.violating_class is not None else '-'}")


if __name__ == "__main__":
    main()
