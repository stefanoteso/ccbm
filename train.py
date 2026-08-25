"""Fit the linear inference layer, on ground-truth concepts (default) or on
a concept probe over frozen CLIP features (--backbone; run embed.py first).

CelebA has no attribute groups (binary target, 39 independent concepts), so
no group-lasso sweep there. --vlm-vocab vocabularies ARE swept though --
group-lasso zeros a concept across all classes, which is non-degenerate for
CUB's 200-way target even without one-hot structure.

Lambda grids are auto-picked (_pick_lam) against the current training data
unless --lasso-lam/--group-lasso-lam is given explicitly.

no-backbone caches (W, b) under models/<dataset>_no_backbone/ and writes
results/<dataset>_no_backbone.csv; --backbone caches a TrainedCBM under
models/<dataset>_backbone/.

Usage:
    uv run python train.py --dataset cub
    uv run python train.py --dataset celeba
    uv run python train.py --backbone --dataset cub
    uv run python train.py --backbone --dataset celeba
"""

from __future__ import annotations

import os

# Force single-threaded BLAS before numpy is imported (read once, at import).
# _pick_lam runs up to `--workers` fits concurrently; without this, each
# worker's BLAS grabs every core too, causing oversubscription. setdefault,
# not overwrite: respects an explicit override from the caller's environment.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import threadpoolctl

from ccbm.adapter import TrainedCBM
from ccbm.data import DATASETS as _DATASETS
from ccbm.data import BACKBONE_DATASETS as _BACKBONE_DATASETS
from ccbm.data import ensure_val_split
from ccbm.features import DEFAULT_CLIP_MODEL, feature_path, load_features
from ccbm.group_lasso import fit_group_lasso_layer
from ccbm.model import concept_f1, fit_concept_probe, fit_inference_layer, label_f1
from ccbm.parallel import init_single_threaded_worker
from ccbm.paths import csv_path, model_dir, model_dir_vlm
from ccbm.vlm import fit_weak_probe

# Anchor-search scan cap -- much smaller than --max-iter, since the scan
# only needs a rough F1/support ranking, not converged models.
_SCAN_MAX_ITER = 200


def _dense_log_grid(lo: float, hi: float, n: int = 20, mid_bias: float = 1.6) -> list[float]:
    """`n` points spanning [lo, hi], log-spaced but denser toward the middle
    (mid_bias > 1) -- a plain geomspace can straddle the narrow F1-collapse
    region and starve pick_sparsity_anchors of distinct targets."""
    u = np.linspace(-1.0, 1.0, n)
    warped = np.sign(u) * np.abs(u) ** mid_bias
    log_lo, log_hi = np.log(lo), np.log(hi)
    log_mid, half_span = (log_lo + log_hi) / 2, (log_hi - log_lo) / 2
    return sorted(np.exp(log_mid + warped * half_span).tolist())


# Seed lambda for _find_collapse_bracket: far below any observed collapse
# point, just needs to be safely "still dense".
_LASSO_SEED_LAM = 1e-7
_GLASSO_SEED_LAM = 1e-6


def build_configs(lasso_lam, group_lasso_lam=()) -> list[tuple[str, str, float]]:
    """The shared (name, kind, param) sweep: always dense, then per-class L1,
    then (optionally) FISTA group-lasso."""
    configs: list[tuple[str, str, float]] = [("dense", "dense", 1.0)]
    configs += [(f"lasso_lam{lam}", "l1", lam) for lam in lasso_lam]
    configs += [(f"grouplasso_lam{lam}", "grouplasso", lam) for lam in group_lasso_lam]
    return configs


def fit_layer(
    kind: str,
    param: float,
    Chat_tr: np.ndarray,
    y_tr: np.ndarray,
    args: argparse.Namespace,
    max_iter: int | None = None,
):
    """Solver dispatch shared by both regimes. `max_iter` defaults to
    args.max_iter (the genuine convergence cap for the final, reported/
    cached fit) but callers doing a cheap approximate scan (_fit_and_eval,
    via _pick_lam) pass a much smaller override -- see _SCAN_MAX_ITER."""
    max_iter = args.max_iter if max_iter is None else max_iter
    if kind == "grouplasso":
        return fit_group_lasso_layer(Chat_tr, y_tr, lam=param, max_iter=max_iter)
    return fit_inference_layer(
        Chat_tr,
        y_tr,
        sparse=(kind == "l1"),
        lam=param,
        max_iter=max_iter,
        verbose=args.backbone,
    )


def _fit_and_eval(
    kind: str,
    lam: float,
    C_tr: np.ndarray,
    y_tr: np.ndarray,
    C_te: np.ndarray,
    y_te: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, float]:
    """Module-level, not a closure, so it's picklable for ProcessPoolExecutor.
    Uses _SCAN_MAX_ITER: only the relative ranking matters here."""
    W, b = fit_layer(kind, lam, C_tr, y_tr, args, max_iter=_SCAN_MAX_ITER)
    f1 = label_f1(y_te, np.argmax(C_te @ W.T + b, axis=1))
    support = float(np.mean(np.sum(W != 0, axis=1)))
    return f1, support


def _find_collapse_bracket(
    kind: str,
    C_tr: np.ndarray,
    y_tr: np.ndarray,
    C_te: np.ndarray,
    y_te: np.ndarray,
    args: argparse.Namespace,
    lam0: float,
    growth: float = 3.0,
    max_steps: int = 30,
) -> tuple[float, float]:
    """Exponential search from `lam0` (x`growth` each step) for the lambda
    range bracketing this run's sparsification transition. Returns (lo, hi):
    `lo` is the first lambda where support visibly starts dropping
    (<0.95x baseline), `hi` is the first where it hits exactly zero.

    Both ends come from one walk -- tracking only the last two steps anchors
    `hi` but can leave `lo` far too close to it if the real degradation
    started much earlier.

    Threshold is on SUPPORT, not F1: F1's chance floor depends on class
    count/imbalance, support doesn't. Sequential but cheap: ~10-15 steps in
    practice, each capped at _SCAN_MAX_ITER.
    """
    lam = lam0
    trace: list[tuple[float, float]] = []  # (lam, support), lam0 first
    for _ in range(max_steps):
        _, support = _fit_and_eval(kind, lam, C_tr, y_tr, C_te, y_te, args)
        trace.append((lam, support))
        if support <= 0.0:
            break
        lam *= growth

    baseline_support = trace[0][1]
    lo = next(
        (lam for lam, supp in trace if baseline_support > 0 and supp < 0.95 * baseline_support),
        trace[0][0],
    )
    hi = next((lam for lam, supp in trace if supp <= 0.0), trace[-1][0])
    return lo, hi


def pick_sparsity_anchors(
    scanned: list[tuple[float, float, float]],
    dense_f1: float,
    targets: tuple[float, ...] = (0.99, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50),
    collapse_frac: float = 0.5,
) -> list[tuple[float, float, float]]:
    """From a scanned [(param, f1, support), ...] list, pick the point
    closest to each target fraction of dense_f1, plus the sparsest point
    still above collapse_frac. Deduped by rounded support, densest first."""
    candidates: list[tuple[float, float, float]] = []
    for t in targets:
        target_f1 = t * dense_f1
        p, f1, supp = min(scanned, key=lambda row: abs(row[1] - target_f1))
        candidates.append((p, f1, supp))

    pre_collapse = [row for row in scanned if row[1] >= collapse_frac * dense_f1]
    if pre_collapse:
        candidates.append(
            min(pre_collapse, key=lambda row: row[2])
        )  # sparsest surviving point

    seen_support: set[float] = set()
    anchors = []
    for p, f1, supp in candidates:
        key = round(supp, 1)
        if key in seen_support:
            continue
        seen_support.add(key)
        anchors.append((p, f1, supp))
    anchors.sort(key=lambda row: -row[2])
    return anchors


def _pick_lam(
    C_tr: np.ndarray,
    y_tr: np.ndarray,
    C_te: np.ndarray,
    y_te: np.ndarray,
    groups: list,
    args: argparse.Namespace,
) -> tuple[list[float], list[float]]:
    """Auto-pick the Lasso/group-lasso lambda grid via an F1-degradation
    anchor search, run against the CURRENT training data so it can't go
    stale. Only scans whichever of --lasso-lam/--group-lasso-lam wasn't
    given explicitly.

    group-lasso is skipped only for CelebA (no groups + binary target, so it
    collapses to plain Lasso) -- not for --vlm-vocab, whose CUB target is
    200-way, making the penalty non-degenerate despite the vocabulary being
    ungrouped.

    Locates each axis's collapse bracket sequentially, then fits the fine
    grid across args.workers processes at once.
    """
    need_lasso = args.lasso_lam is None
    need_glasso = args.group_lasso_lam is None and (bool(groups) or args.vlm_vocab is not None)
    lasso_lam = args.lasso_lam
    glasso_lam = args.group_lasso_lam if args.group_lasso_lam is not None else []
    if not (need_lasso or need_glasso):
        return lasso_lam, glasso_lam

    # The bracket search is sequential, so nothing else is running to be
    # oversubscribed -- raise BLAS threads for it via threadpoolctl (not the
    # env var, which only takes effect at process start). Restores to 1 on
    # __exit__, before the ProcessPoolExecutor below forks.
    with threadpoolctl.threadpool_limits(limits=args.workers):
        dense_f1, _ = _fit_and_eval("dense", 1.0, C_tr, y_tr, C_te, y_te, args)
        print(f"  auto-anchor search: dense F1={dense_f1:.4f}", flush=True)

        lasso_grid: list[float] = []
        glasso_grid: list[float] = []
        if need_lasso:
            lo, hi = _find_collapse_bracket(
                "l1", C_tr, y_tr, C_te, y_te, args, lam0=_LASSO_SEED_LAM
            )
            lasso_grid = _dense_log_grid(lo, hi)
            print(f"  Lasso collapse bracket: [{lo:.3g}, {hi:.3g}]", flush=True)
        if need_glasso:
            lo, hi = _find_collapse_bracket(
                "grouplasso", C_tr, y_tr, C_te, y_te, args, lam0=_GLASSO_SEED_LAM
            )
            glasso_grid = _dense_log_grid(lo, hi)
            print(f"  group-lasso collapse bracket: [{lo:.3g}, {hi:.3g}]", flush=True)

    jobs = [("l1", lam) for lam in lasso_grid] + [
        ("grouplasso", lam) for lam in glasso_grid
    ]
    print(
        f"  auto-anchor search: fitting {len(jobs)} candidates across "
        f"up to {args.workers} worker processes...",
        flush=True,
    )
    results: dict[tuple[str, float], tuple[float, float]] = {}
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(jobs)),
        initializer=init_single_threaded_worker,
    ) as ex:
        futs = {
            ex.submit(_fit_and_eval, kind, lam, C_tr, y_tr, C_te, y_te, args): (
                kind,
                lam,
            )
            for kind, lam in jobs
        }
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()

    if need_lasso:
        scanned = [(lam, *results[("l1", lam)]) for lam in lasso_grid]
        anchors = pick_sparsity_anchors(scanned, dense_f1)
        lasso_lam = [lam for lam, _, _ in anchors]
        print(f"  auto-picked Lasso lambda anchors: {lasso_lam}", flush=True)
    if need_glasso:
        scanned = [(lam, *results[("grouplasso", lam)]) for lam in glasso_grid]
        anchors = pick_sparsity_anchors(scanned, dense_f1)
        glasso_lam = [lam for lam, _, _ in anchors]
        print(f"  auto-picked group-lasso lambda anchors: {glasso_lam}", flush=True)

    return lasso_lam, glasso_lam


def _fit_or_load_wb(
    cache_path: Path, kind: str, param: float, Chat_tr, y_tr, args: argparse.Namespace
):
    if cache_path.exists() and not args.refit:
        print(f"  (loading cached {cache_path})", flush=True)
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    W, b = fit_layer(kind, param, Chat_tr, y_tr, args)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump((W, b), f)
    return W, b


def _print_split_summary(
    train_n: int, test_n: int, n_concepts: int, class_names: list[str], y_tr: np.ndarray
) -> None:
    """Uniform data-summary line; adds a positive rate when the target is
    binary (detected from the data, not a per-dataset special case)."""
    msg = f"train={train_n}, test={test_n}, concepts={n_concepts}, classes={len(class_names)}"
    if len(class_names) == 2:
        msg += f", train positive rate={float(np.mean(y_tr)):.3f}"
    print(msg, flush=True)


def _load_backbone(args: argparse.Namespace):
    """--backbone loading: CLIP features -> concept probe -> soft concept
    predictions C. groups/class_names/attribute_names are re-read from the
    loader rather than the .npz, to avoid drift."""
    feat = load_features(feature_path(args.dataset))
    loader, default_root = _DATASETS[args.dataset]
    data = loader(default_root)
    is_train, is_test = feat["split"] == 0, feat["split"] == 2
    Z_tr, Z_te = feat["features"][is_train], feat["features"][is_test]
    C_gt_tr, C_gt_te = feat["concept_labels"][is_train], feat["concept_labels"][is_test]
    y_tr, y_te = feat["labels"][is_train].astype(int), feat["labels"][is_test].astype(int)
    groups = data.attribute_groups
    class_names, attribute_names = data.class_names, data.attribute_names
    out_dir = Path(model_dir(args.dataset, args.backbone))
    probe_desc = (
        f"{C_gt_tr.shape[1]} concepts ({len(groups)} one-hot groups)"
        if groups
        else f"{C_gt_tr.shape[1]} independent binary concepts (no one-hot groups)"
    )
    _print_split_summary(Z_tr.shape[0], Z_te.shape[0], C_gt_tr.shape[1], class_names, y_tr)

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_path = out_dir / "_probe.pkl"
    if probe_path.exists() and not args.refit:
        print(f"loading cached concept probe from {probe_path}", flush=True)
        with open(probe_path, "rb") as f:
            probe = pickle.load(f)
    else:
        print(
            f"fitting concept probe on {Z_tr.shape[0]} train images, {probe_desc}...",
            flush=True,
        )
        probe = fit_concept_probe(Z_tr, C_gt_tr, groups=groups)
        with open(probe_path, "wb") as f:
            pickle.dump(probe, f)
    C_tr, C_te = probe.logits(Z_tr), probe.logits(Z_te)
    print(
        f"concept F1 (test, macro): {concept_f1(C_gt_te, probe.hard_labels(Z_te)):.3f}",
        flush=True,
    )
    return C_tr, C_te, y_tr, y_te, groups, out_dir, probe, class_names, attribute_names


def _load_weak_vlm(args: argparse.Namespace):
    """--vlm-vocab loading: score_concepts.py's precomputed CLIP scores,
    calibrated into [0,1]. No probe fit, no groups."""
    scores_path = Path(
        f"features/{args.dataset}_{DEFAULT_CLIP_MODEL.lower()}_{args.vlm_vocab}_scores.npz"
    )
    with np.load(scores_path, allow_pickle=True) as d:
        scores, concepts = d["scores"], list(d["concepts"])
        labels, split = d["labels"].astype(int), d["split"]
    # score_concepts.py copies `split` straight out of the feature .npz, which
    # can predate ensure_val_split (see kstar_cdf_vlm.load_scores) -- re-derive
    # the val bucket here too, or --vlm-vocab could silently train on a
    # different (uncarved, val-inflated) train set than every other regime.
    split = ensure_val_split(split, labels)
    is_train, is_test = split == 0, split == 2
    scores_tr, scores_te = scores[is_train], scores[is_test]
    y_tr, y_te = labels[is_train], labels[is_test]

    loader, default_root = _DATASETS[args.dataset]
    class_names = loader(default_root).class_names
    out_dir = Path(model_dir_vlm(args.dataset, args.vlm_vocab))
    _print_split_summary(scores_tr.shape[0], scores_te.shape[0], len(concepts), class_names, y_tr)

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_path = out_dir / "_probe.pkl"
    if probe_path.exists() and not args.refit:
        print(f"loading cached weak-vlm calibration from {probe_path}", flush=True)
        with open(probe_path, "rb") as f:
            probe = pickle.load(f)
    else:
        print(
            f"calibrating {len(concepts)} zero-shot CLIP concept scores into [0,1] "
            f"(per-concept train min/max, clipped)...",
            flush=True,
        )
        probe = fit_weak_probe(scores_tr, concepts)
        with open(probe_path, "wb") as f:
            pickle.dump(probe, f)
    C_tr, C_te = probe.calibrate(scores_tr), probe.calibrate(scores_te)
    print(
        "no ground-truth concept annotations for this regime (zero-shot weak "
        "supervision) -- concept F1 not applicable",
        flush=True,
    )
    return C_tr, C_te, y_tr, y_te, [], out_dir, probe, class_names, concepts


def _load_no_backbone(args: argparse.Namespace):
    """no-backbone loading: ground-truth concepts directly, no probe."""
    loader, default_root = _DATASETS[args.dataset]
    data = loader(default_root)
    is_train, is_test = data.split == 0, data.split == 2
    C_tr, C_te = data.concept_labels[is_train], data.concept_labels[is_test]
    y_tr, y_te = data.labels[is_train], data.labels[is_test]
    groups = data.attribute_groups
    out_path = Path(csv_path(args.dataset, args.backbone))
    cache_dir = Path(model_dir(args.dataset, args.backbone))
    _print_split_summary(C_tr.shape[0], C_te.shape[0], C_tr.shape[1], data.class_names, y_tr)
    return C_tr, C_te, y_tr, y_te, groups, cache_dir, out_path


def _train(args: argparse.Namespace) -> None:
    """Shared driver: load data, fit dense + the Lasso/group-lasso sweep,
    cache each config and report label F1/support."""
    if args.backbone:
        loader = _load_weak_vlm if args.vlm_vocab else _load_backbone
        C_tr, C_te, y_tr, y_te, groups, cache_dir, probe, class_names, attribute_names = (
            loader(args)
        )
    else:
        C_tr, C_te, y_tr, y_te, groups, cache_dir, out_path = _load_no_backbone(args)
        fieldnames = [
            "sparsity",
            "label_f1",
            "avg_nonzero_weights_per_class",
            "global_concept_footprint",
        ]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if out_path.exists() and not args.refit:
            with open(out_path, newline="") as f:
                done = {r["sparsity"] for r in csv.DictReader(f)}
            if done:
                print(
                    f"resuming: {len(done)} configs already in {out_path}: {sorted(done)}",
                    flush=True,
                )
        else:
            with open(out_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    lasso_lam, glasso_lam = _pick_lam(C_tr, y_tr, C_te, y_te, groups, args)
    configs = build_configs(lasso_lam, glasso_lam)

    for ci, (name, kind, param) in enumerate(configs):
        model_path = cache_dir / f"{name}.pkl"
        if args.backbone:
            already_done = model_path.exists() and not args.refit
            skip_msg = f"already cached at {model_path}"
        else:
            already_done = name in done
            skip_msg = f"already in {out_path}"
        if already_done:
            print(f"[{ci + 1}/{len(configs)}] skipping {name}, {skip_msg}", flush=True)
            continue
        print(f"[{ci + 1}/{len(configs)}] fitting {name}...", flush=True)

        if args.backbone:
            W, b = fit_layer(kind, param, C_tr, y_tr, args)
        else:
            W, b = _fit_or_load_wb(model_path, kind, param, C_tr, y_tr, args)

        y_hat = np.argmax(C_te @ W.T + b, axis=1)
        lf1 = label_f1(y_te, y_hat)
        avg_support = float(np.mean(np.sum(W != 0, axis=1)))
        print(
            f"{name:14s} F1={lf1:.3f}  avg support={avg_support:.1f}  "
            f"global footprint={int(np.any(W != 0, axis=0).sum())}",
            flush=True,
        )

        if args.backbone:
            model = TrainedCBM(
                concept_probe=probe,
                W=W,
                b=b,
                concept_groups=groups,
                class_names=class_names,
                attribute_names=attribute_names,
            )
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
            print(f"  saved to {model_path}", flush=True)
        else:
            row = {
                "sparsity": name,
                "label_f1": lf1,
                "avg_nonzero_weights_per_class": avg_support,
                "global_concept_footprint": int(np.any(W != 0, axis=0).sum()),
            }
            with open(out_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

    if not args.backbone:
        with open(out_path, newline="") as f:
            n = len(list(csv.DictReader(f)))
        print(f"\n{n} total rows in {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        action="store_true",
        help="fit on a concept probe over CLIP features (embed.py) instead of ground-truth concepts",
    )
    parser.add_argument(
        "--dataset", choices=list(_DATASETS), default="cub"
    )
    parser.add_argument(
        "--vlm-vocab",
        default=None,
        help="use zero-shot CLIP concept scores (score_concepts.py) calibrated into [0,1] "
        "instead of a probe fit on ground-truth concepts -- implies --backbone. Value is "
        "the vocab stem, e.g. lfcbm_cub_filtered or vlgcbm_cub_filtered (must match an "
        "existing features/<dataset>_<model>_<vocab>_scores.npz).",
    )
    parser.add_argument(
        "--lasso-lam",
        type=float,
        nargs="+",
        default=None,
        help="lambda per per-class L1 (Lasso) variant (larger = sparser, same convention as "
        "--group-lasso-lam). If omitted, auto-picked via an F1-degradation anchor search "
        "against this run's own training data (see _pick_lam).",
    )
    parser.add_argument(
        "--group-lasso-lam",
        type=float,
        nargs="+",
        default=None,
        help="lambda per GLOBAL (across-class) group-lasso variant (ccbm.group_lasso FISTA) -- "
        "larger = sparser. If omitted, auto-picked the same way as --lasso-lam (empty only for "
        "CelebA, whose binary target makes group-lasso redundant with Lasso; see _pick_lam).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=2000,
        help="epoch/iteration cap, shared by every solver (see fit_layer) -- a genuine "
        "convergence cap for dense/group-lasso, effectively a sparsity-pattern cap for L1 "
        "(SAGA rarely fully converges on near-separable --backbone data anyway).",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="ignore cached probe/models and refit from scratch",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="worker processes for the auto anchor search (_pick_lam) -- each candidate "
        "lambda's fit is single-threaded, so this is the knob for using a many-core "
        "machine; irrelevant when --lasso-lam/--group-lasso-lam are both given explicitly.",
    )
    args = parser.parse_args()

    # --backbone-the-flag is validated against BACKBONE_DATASETS (needs a
    # trained CLIP probe + GT concept labels); --vlm-vocab reuses the same
    # loading branch but needs neither (_load_weak_vlm reads score_concepts.py's
    # precomputed scores directly), so it's exempt -- e.g. cifar100 has vlm
    # scores but no concept labels, so it's not in BACKBONE_DATASETS at all.
    explicit_backbone = args.backbone
    if args.vlm_vocab:
        args.backbone = True
    if explicit_backbone and args.dataset not in _BACKBONE_DATASETS:
        parser.error(
            f"--backbone supports only {list(_BACKBONE_DATASETS)}, not {args.dataset!r}"
        )

    _train(args)


if __name__ == "__main__":
    main()
