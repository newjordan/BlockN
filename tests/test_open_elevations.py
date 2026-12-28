"""Analytic apertures between opaque surfaces, no pixel-size cutoff."""
import numpy as np
import pytest

from core.architecture.projection import open_elevations, perspective


def test_angled_section_across_sloping_edge_and_coincident_faces():
    # Eye off origin, sight along (3, 4). Bottom screen top rises from
    # 1 to 3 m at run 4. At the cut its slope is 1/2, not 3/4.
    eye = np.array([1., 3., -2.])
    faces = np.array([
        [[-1, -2, 4], [1, -2, 4], [-1, 1, 4]],
        [[-1, 1, 4], [1, -2, 4], [1, 3, 4]],
        [[0, 2, 2], [0, 4, 2], [0, 4, 3]],  # coplanar
        [[0, 4, 2], [0, 9, 2], [1, 1, 2]],  # edge on section
        [[-1, 1.5, 2], [0, 1.5, 2], [-1, 3, 2]],  # isolated point
        [[-1, 0, -1], [1, 0, -1], [0, 2, -1]],
    ]) @ np.array([[.8, 0, -.6], [0, 1, 0], [.6, 0, .8]]) + eye
    windows = open_elevations(faces, eye, (3, 4), limits=(0, 80))
    np.testing.assert_allclose(windows, [[np.degrees(np.arctan(.5)), 45],
                                         [np.degrees(np.arctan(4.5)), 80]], rtol=0, atol=1e-10)


def test_near_cut_and_overlapping_masks_match_perspective():
    faces = np.array([[[-1, 1, 2], [1, 1, 2], [0, -2, -1]],
                      [[-1, 1, 3], [1, 1, 3], [0, 3, 3]],
                      [[-1, -3, 1], [1, -3, 1], [0, 0, -1]]], dtype=float)
    eye = (0, 0, 0)
    # Lower envelope at run .75 has rise -.25. Overlap extends to 45°.
    gaps = open_elevations(faces, eye, (0, 1), near=.75)
    # Separate lower face spans slopes -2.625/.75 to -3/1.
    a, b, c = np.degrees(np.arctan([-3.5, -3, -1/3]))
    np.testing.assert_allclose(gaps, [[-90, a], [b, c], [45, 90]])
    _, hits = perspective(faces, eye, (0, 0, 1), 51, 203, near=.75)
    angles = np.degrees(np.arctan((101-np.arange(203))/25.5))
    np.testing.assert_array_equal(hits[:, 25] == -1,
                                  np.logical_or.reduce([(a < angles) & (angles < b) for a, b in gaps]))
    assert not open_elevations(faces, eye, (0, 1), limits=(0, 30))
    assert open_elevations(faces[:0], eye, (0, 1)) == [(-90, 90)]
    for heading, opts in [((0, 0), {}), ((0, 1), dict(near=0)), ((0, 1), dict(limits=(20, 10)))]:
        with pytest.raises(ValueError):
            open_elevations(faces, eye, heading, **opts)
