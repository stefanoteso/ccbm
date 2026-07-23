import numpy as np
import pytest

from ccbm.vlm import fit_weak_probe


def test_calibrate_reproduces_exact_zero_one_on_train_scores():
    rng = np.random.default_rng(0)
    scores_tr = rng.uniform(0.1, 0.35, size=(50, 4))  # CLIP-cosine-similarity-like range
    probe = fit_weak_probe(scores_tr, concepts=["a", "b", "c", "d"])

    calibrated = probe.calibrate(scores_tr)
    np.testing.assert_allclose(calibrated.min(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(calibrated.max(axis=0), 1.0, atol=1e-9)


def test_calibrate_clips_out_of_train_range_scores_into_bounds():
    """The whole point of clip+rescale over plain rescale: a test-time score
    outside the train-observed [lo, hi] must still land in [0,1], not
    outside it -- this is the soundness property the certificate machinery's
    [0,1]-box assumption depends on (see ccbm.vlm's module docstring)."""
    rng = np.random.default_rng(1)
    scores_tr = rng.uniform(0.1, 0.35, size=(50, 4))
    probe = fit_weak_probe(scores_tr, concepts=["a", "b", "c", "d"])

    above_max = probe.hi + 10.0
    below_min = probe.lo - 10.0
    far_out_of_range = np.stack([above_max, below_min])

    calibrated = probe.calibrate(far_out_of_range)
    assert np.all(calibrated >= 0.0) and np.all(calibrated <= 1.0)
    np.testing.assert_allclose(calibrated[0], 1.0)  # far above max -> clipped to 1
    np.testing.assert_allclose(calibrated[1], 0.0)  # far below min -> clipped to 0


def test_calibrate_handles_constant_column_without_nan_or_inf():
    """A 462-dim VLM-CBM vocabulary can plausibly include a dead/constant
    concept (hi == lo on the train split) -- the 1e-6 floor on the
    denominator (see WeakConceptProbe.calibrate) must keep this finite."""
    scores_tr = np.array([[0.2, 0.5], [0.2, 0.6], [0.2, 0.7]])  # column 0 constant
    probe = fit_weak_probe(scores_tr, concepts=["const", "varies"])

    calibrated = probe.calibrate(scores_tr)
    assert np.all(np.isfinite(calibrated))
    np.testing.assert_allclose(calibrated[:, 0], 0.0)  # constant column: no signal, clipped to 0


def test_calibrate_accepts_both_1d_and_2d_input():
    rng = np.random.default_rng(2)
    scores_tr = rng.uniform(0.1, 0.35, size=(50, 3))
    probe = fit_weak_probe(scores_tr, concepts=["a", "b", "c"])

    single = probe.calibrate(scores_tr[0])
    batch = probe.calibrate(scores_tr[:1])
    assert single.shape == (3,)
    assert batch.shape == (1, 3)
    np.testing.assert_allclose(single, batch[0])


def test_logits_raises_not_implemented():
    """Pins the intentional boundary: this regime never recomputes concepts
    from a fresh image (no CLIP text embeddings are persisted), so calling
    the ConceptProbe-compatible .logits() must fail loudly, not silently."""
    probe = fit_weak_probe(np.ones((5, 2)), concepts=["a", "b"])
    with pytest.raises(NotImplementedError):
        probe.logits(np.zeros(8))
