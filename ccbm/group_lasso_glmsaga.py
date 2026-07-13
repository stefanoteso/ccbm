"""Group-lasso multinomial logistic regression via MadryLab's glm_saga --
the exact solver VLG-CBM's official implementation uses for its sparse final
layer (their README credits it directly: "Sparse final layer training:
https://github.com/MadryLab/glm_saga"). Verified against the installed
package source (glm_saga/elasticnet.py): same grouping (per-concept column
across all classes), same proximal operator (group_threshold, pure L2 group
norm, alpha=1), same loss (multinomial cross-entropy).

Used instead of ccbm.group_lasso's from-scratch FISTA solver specifically
when exact implementation parity with VLG-CBM matters for a reported result
(as opposed to ccbm.group_lasso, which solves the identical mathematical
problem but with a different -- batch FISTA vs. minibatch proximal SAGA --
algorithm).

Isolated in its own module (like ccbm/features.py) since it's the only other
place in ccbm that imports torch. Requires the `grouplasso` optional
dependency group (`uv sync --extra grouplasso`).
"""

from __future__ import annotations

import numpy as np


def fit_group_lasso_glmsaga_layer(
    C_train: np.ndarray,
    y_train: np.ndarray,
    lam: float,
    lr: float = 0.01,
    max_epochs: int = 2000,
    tol: float = 1e-6,
    batch_size: int | None = None,
    verbose: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """ccbm.model.fit_inference_layer-compatible entry point: (W, b) with W
    of shape (m, k), b of shape (m,).

    batch_size=None means full-batch (matches ccbm.group_lasso's FISTA,
    which is also a batch method) -- glm_saga's SAGA variance reduction
    still applies, it just degenerates to one "batch" per epoch.

    NOTE: glm_saga's group_threshold divides each weight column by its own
    L2 norm (`weight - lam*weight/norm`) with no zero-guard. A column stays
    at exactly the zero it was initialized to whenever the corresponding
    concept has zero variance in the training data (its gradient is exactly
    zero at every step, e.g. an attribute majority-voted absent for every
    single class) -- CUB has 137/312 such concepts. That makes `weight/norm`
    a literal 0/0 = NaN, and `NaN * (norm > lam) = NaN` in IEEE float
    (`False` does not rescue it), which then poisons every logit through the
    matmul (`0 * NaN = NaN`). This is a real bug in the upstream library, not
    a numerical-tuning issue -- reproduced independently of lr/lam/tol.
    Worked around here (without touching glm_saga's code, so the solver
    itself is still exactly theirs) by dropping zero-variance concept
    columns before fitting -- they can never take a nonzero weight in any
    correct solution anyway -- and reinserting them as exact zeros in the
    returned W.

    NOTE: glm_saga's own source (elasticnet.py) states "Solver assumes
    standardized input". Fed raw 0/1 concept columns, the solver never
    escapes the uniform-prediction objective (ln(num_classes)) regardless of
    lr -- ill-conditioning from wildly varying column frequencies, not
    near-separability. Fixed by standardizing live columns to zero
    mean/unit variance before fitting, then mapping the returned (W, b)
    back to raw concept space (W_raw = W_std / std, b_raw = b_std -
    W_std @ (mean / std)) so downstream code (certify/oracle) keeps working
    in the same concept-value space as every other fit in this codebase.
    This affine reparameterization preserves both W's per-column support and
    the cross-class weight-difference support that Prop 2 relies on (since
    std > 0 for live columns), so it cannot change any universal-CAXp
    finding -- it only fixes solver conditioning.

    NOTE 2: full-batch (default) proximal SAGA on this problem does not
    monotonically decrease -- it passes through a good minimum after some
    tens of epochs and then drifts back up (observed directly: objective
    5.334 -> 5.313 -> 5.405 over 60 epochs at lr=0.05, lam=0.01), even with
    lr well below the analytic 1/L step size that makes ccbm.group_lasso's
    own FISTA solver strictly monotone. This is glm_saga's SAGA
    variance-reduction table interacting with a fixed (non-decaying) lr,
    not a bug -- but it means the *last* epoch's weights are not the ones
    to report. Worked around by checkpointing the lowest-objective (W, b)
    seen across `max_epochs`, evaluated in `eval_every`-epoch chunks (again,
    without modifying glm_saga's own code).
    """
    import torch
    from glm_saga.elasticnet import (
        IndexedTensorDataset,
        elastic_loss_and_acc_loader,
        train_saga,
    )
    from torch.utils.data import DataLoader

    n, k = C_train.shape
    m = int(y_train.max()) + 1

    live = np.nonzero(C_train.var(axis=0) > 0)[0]
    C_live = C_train[:, live]
    mean = C_live.mean(axis=0)
    std = C_live.std(axis=0)
    C_std = (C_live - mean) / std

    X = torch.tensor(C_std, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.long)

    linear = torch.nn.Linear(len(live), m)
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.zero_()

    loader = DataLoader(
        IndexedTensorDataset(X, y), batch_size=batch_size or n, shuffle=True
    )

    eval_every = max(1, max_epochs // 20)
    best_obj = float("inf")
    best_W = linear.weight.detach().clone()
    best_b = linear.bias.detach().clone()
    state = None
    epochs_done = 0
    while epochs_done < max_epochs:
        chunk = min(eval_every, max_epochs - epochs_done)
        state = train_saga(
            linear,
            loader,
            lr=lr,
            nepochs=chunk,
            lam=lam,
            alpha=1.0,
            group=True,
            verbose=verbose,
            state=state,
            tol=tol,
            n_ex=n,
            n_classes=m,
            family="multinomial",
        )
        epochs_done += chunk
        with torch.no_grad():
            obj, _ = elastic_loss_and_acc_loader(
                linear, loader, lam, alpha=1.0, family="multinomial"
            )
        obj = float(obj)
        if obj < best_obj:
            best_obj = obj
            best_W = linear.weight.detach().clone()
            best_b = linear.bias.detach().clone()

    W_std = best_W.numpy().astype(np.float64)
    b_std = best_b.numpy().astype(np.float64)
    W_live = W_std / std
    b_raw = b_std - W_std @ (mean / std)

    W = np.zeros((m, k), dtype=np.float64)
    W[:, live] = W_live
    return W, b_raw
