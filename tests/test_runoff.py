import numpy as np
import pytest

from core.architecture.runoff import vertical_landings


def test_crossing_and_clipped_drop():
    # Interior cuts at Z=0: two ramps cross at X=.4. The descending one
    # starts above the release. A 2 mm interruption sits over both ramps.
    faces = np.array([[[0, 0, -1], [0, 0, 1], [2, 2, -1]],
                      [[0, .8, -1], [0, .8, 1], [2, -1.2, -1]],
                      [[.211, .6, 0], [.211, .6, 1], [.213, .6, 0]]])
    hits = vertical_landings(faces, 0, 1.1, y=.7, z=0)
    assert [h.faces for h in hits] == [(0,), (1,), (2,), (1,), (0,), (1,), ()]
    np.testing.assert_allclose([h.right for h in hits], [.1, .211, .213, .4, .7, 1, 1.1])
    np.testing.assert_allclose([h.y_left for h in hits], [0, .7, .6, .587, .4, .1, -np.inf])
    np.testing.assert_allclose([h.y_right for h in hits], [.1, .589, .6, .4, .7, -.2, -np.inf])


def test_closed_seam_not_arbitrary_winner():
    # Opposite sides meet; neither the wall nor a downward canopy receives.
    faces = np.array([[[0, 0, 0], [0, 0, 1], [1, 0, 0]],
                      [[0, 0, 0], [1, 0, 0], [0, 0, -1]],
                      [[0, 0, 0], [0, 1, 0], [1, 0, 0]],
                      [[0, 1, -1], [2, 1, -1], [0, 1, 1]]], dtype=float)
    before = faces.copy()
    for z, ids in [(-.005, (1,)), (0., (0, 1)), (.005, (0,))]:
        hit, = vertical_landings(faces, 0, .5, y=2, z=z)
        assert hit == (0, .5, 0, 0, ids)
    np.testing.assert_array_equal(faces, before)
    with pytest.raises(ValueError):
        vertical_landings(faces, .5, .5, y=2, z=0)
    faces[0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        vertical_landings(faces, 0, .5, y=2, z=0)
