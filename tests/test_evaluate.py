import numpy as np
import pytest

from experiments.evaluate import ProfileSpec, paired_animals, phase_metrics
from rstar_marvel.bridge import Grid


def test_profiles_use_physical_mm_and_animal_pairs():
    grid = Grid.diagonal((3, 3, 19), (2., 2., .5), (-2., -2., -4.5))
    x = -4.5 + np.arange(19) * .5
    target = np.broadcast_to(np.clip(.5 - x / 2, 0, 1), grid.shape).copy()
    prediction = np.broadcast_to(np.clip(.5 - (x - 1) / 2, 0, 1), grid.shape).copy()
    stats, trace = phase_metrics(prediction, target, np.ones(grid.shape, bool), grid, [[0., 0., 0.]],
                                 [[0., 0., 1.]], ProfileSpec(3., 31))
    assert stats["wall_mae_mm"] == pytest.approx(1.)
    assert stats["measurable_profiles"] == 1
    assert trace[0].shape == (31,)
    rows = [dict(animal_id=animal, scan_id=scan, phase=1, group="G1", condition=condition, wall_mae_mm=value)
            for animal, scan, error in (("animal1", "scanA", 3.), ("animal1", "scanB", 1.), ("animal2", "scanC", 1.))
            for condition, value in (("static", error), ("marvel", .5))]
    paired = paired_animals(rows, ["static", "marvel"])
    assert paired["animal_differences"] == {"animal1": 1.5, "animal2": .5}
    assert paired["mean_difference"] == 1.
