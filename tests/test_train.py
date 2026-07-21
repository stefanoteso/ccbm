"""Tests for train.py's Support/Footprint anchor search."""


def test_pick_sparsity_anchors_picks_distinct_targets():
    from train import pick_sparsity_anchors

    # synthetic monotone degradation: param in [0,1] denser->sparser
    curve = {0.0: (1.00, 10.0), 0.2: (0.99, 8.0), 0.4: (0.95, 6.0),
             0.6: (0.90, 4.0), 0.8: (0.60, 2.0), 1.0: (0.10, 1.0)}
    scanned = [(p, f1, supp) for p, (f1, supp) in curve.items()]

    anchors = pick_sparsity_anchors(scanned, dense_f1=1.0)
    supports = [supp for _, _, supp in anchors]
    assert supports == sorted(supports, reverse=True)  # densest -> sparsest
    assert len(set(supports)) == len(supports)  # no duplicate-support rows


def test_pick_sparsity_anchors_handles_flat_then_cliff():
    """When F1 is flat until a sharp collapse (no scanned point near some
    target), the anchor search must not silently return a point deep inside
    the collapsed region for a target that was never actually reached."""
    from train import pick_sparsity_anchors

    curve = {0.0: (0.93, 20.0), 0.3: (0.93, 15.0), 0.6: (0.90, 6.0), 1.0: (0.05, 1.0)}
    scanned = [(p, f1, supp) for p, (f1, supp) in curve.items()]

    anchors = pick_sparsity_anchors(scanned, dense_f1=0.93, targets=(0.99, 0.95, 0.90))
    # the "last pre-collapse" point (support=6.0, f1=0.90) must be present
    assert any(abs(supp - 6.0) < 1e-9 for _, _, supp in anchors)
    # the fully-collapsed point (support=1.0) must not be chosen for any of the 3 targets
    assert not any(abs(supp - 1.0) < 1e-9 for _, _, supp in anchors)
