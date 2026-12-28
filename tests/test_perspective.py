"""The first surface, not the nearest member centre or a projected AABB."""
import numpy as np
import pytest

from core.architecture.projection import perspective


def test_oblique_first_hits_match_independent_ray_triangle_solves():
    # Looking towards -Z. First triangle crosses the eye plane; second
    # straddles near with one vertex left; third is a backstop.
    eye = np.array([3., 2., 4.])
    triangles = eye + np.array([
        [[-2., -1., -1.], [3., -2., -7.], [1., 1., 1.]],
        [[-1., 1., -.1], [2., -1., -.23], [.7, 1., -2.]],
        [[-10., 9., -3.], [10., 9., -3.], [0., -12., -3.]],
        [[1., -1., 1.], [-2., -2., 1.], [0., 3., 3.]],
    ])
    depth, index = perspective(triangles, eye, eye-[0, 0, 1], 19, 14, hfov=90., near=.5)
    assert set(np.unique(index)) == {0, 1, 2}
    for y, x in np.ndindex(14, 19):
        ray = np.array([(x-9)/9.5, (6.5-y)/9.5, -1.])
        hits = []
        for i, (a, b, c) in enumerate(triangles):
            u, v, t = np.linalg.solve(np.column_stack((b-a, c-a, -ray)), eye-a)
            if min(u, v, 1-u-v) >= -1e-10 and t >= .5:
                hits.append((t, i))
        t, i = min(hits)
        assert index[y, x] == i
        assert depth[y, x] == pytest.approx(t, abs=1e-10)


def test_y_up_side_view_misses_and_invalid_cameras():
    # Facing +X, screen right is +Z. Only the top right sample hits.
    triangles = np.array([[[2, .7, 1], [2, 1.6, 1], [2, 1.3, 2]]])
    eye, target = (0, 0, 0), (1, 0, 0)
    depth, index = perspective(triangles, eye, target, 3, 3, hfov=90.)
    assert np.argwhere(index == 0).tolist() == [[0, 2]]
    assert depth[0, 2] == 2 and np.isposinf(depth[index == -1]).all()
    _, behind = perspective(triangles, target, eye, 3, 3)
    assert (behind == -1).all()
    for bad in [dict(near=0), dict(hfov=180), dict(up=target), dict(near=np.nan)]:
        with pytest.raises(ValueError):
            perspective(triangles, eye, target, 3, 3, **bad)
