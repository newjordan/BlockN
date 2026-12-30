from collections import Counter
from itertools import product

import numpy as np
import pytest

from core.architecture import kaifeng_hongqiao as q
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module')
def logs():
    return {x: q.locking_log(x) for x in q.LOCKS}


def lane(n, z):
    return [m.apply_translation([0, 0, z]) for m in q.sticks(n)]


def check_run(run, z, logs):
    xs = q.POLYGONS[len(run)][0][1:-1]
    t = np.concatenate([m.triangles for m in run])
    for x, log in logs.items():
        error, area, stop = q.engagement(t, log.triangles, x, z, x in xs)
        assert error < 1e-10 and area > .16
        assert stop == pytest.approx(.0152)
    for x, a, b in zip(xs, run, run[1:]):
        assert q.continuity(a.triangles, b.triangles, x) < 1e-10


def test_interleave_and_lock_stock_balance(logs):
    for x, log in logs.items():
        assert log.is_volume and log.euler_number == 2 and log.body_count == 1
        # Octagon before the housings: four 60 x 100 mm corner triangles.
        stock = 11.4*(.44**2-2*.06*.10)
        assert log.volume == pytest.approx(stock-23*.34*.04*(.32+.06))
        for n, _ in q.LANES:
            sign = 1 if x in q.POLYGONS[n][0] else -1
            assert q.axis(n, x)-q.axis(7-n, x) == pytest.approx(sign*.56)
    for n, z in q.LANES:
        check_run(lane(n, z), z, logs)


@pytest.mark.parametrize('n,z', [(3, -.46), (4, 0)])
def test_closed_sticks_and_fitted_abutments(n, z):
    run = lane(n, z)
    assert all(m.is_volume and m.body_count == 1 and m.euler_number == 2 for m in run)
    bank = dict(q.wharf())
    for s, end in [(-1, run[0]), (1, run[-1])]:
        v = end.vertices
        sole = v[np.isclose(v[:, 1], bank['bed'].bounds[1, 1])]
        assert len(sole) == 4 and np.ptp(sole[:, 0]) > .21
        assert (s*sole[:, 0]).min() >= bank['bed'].bounds[0, 0]
        heel = v[np.isclose(s*v[:, 0], bank['sill'].bounds[0, 0])]
        assert len(heel) == 4 and heel[:, 1].max() < bank['sill'].bounds[1, 1]


@pytest.mark.parametrize('i,axis', list(product(range(12), range(3))))
def test_one_slipped_stick_or_lock_breaks_the_weave(i, axis, logs):
    n, z = (3, -.46) if i < 3 else (4, 0.)
    run = lane(n, z)
    offset = .005*np.eye(3)[axis]
    if i < 7:
        run[i if n == 3 else i-3].apply_translation(offset)
    else:
        x = q.LOCKS[i-7]
        logs = {**logs, x: logs[x].copy().apply_translation(offset)}
    with pytest.raises(AssertionError):
        check_run(run, z, logs)


def test_open_mitre_without_disturbing_a_single_log(logs):
    run = lane(4, 0)
    left, right = run[1:3]
    v = left.vertices
    v[(v[:, 0] == 0) & (v[:, 1] > 6.2), 0] -= .012
    assert left.is_volume
    t = np.concatenate([m.triangles for m in run])
    for x, log in logs.items():
        assert q.engagement(t, log.triangles, x, 0, x in (-8, 0, 8))[0] < 1e-10
    assert q.continuity(left.triangles, right.triangles, 0) == pytest.approx(.012)


def test_shaved_stop_retains_all_bearing_faces(logs):
    t = np.concatenate([m.triangles for m in lane(4, 0)])
    log = logs[0].copy()
    v = log.vertices
    lip = np.isclose(v[:, 2], .17) & np.isclose(v[:, 1], 5.98)
    assert lip.sum() == 3
    v[lip, 1] -= .01
    assert log.is_volume
    error, area, stop = q.engagement(t, log.triangles, 0, 0, True)
    assert error < 1e-10 and area > .16
    assert stop == pytest.approx(.0114)


def test_passing_cut_too_deep_without_opening_either_mitre(logs):
    run = lane(3, -.46)
    middle = run[1]
    middle.vertices[abs(middle.vertices[:, 0]) < .17, 1] -= .009
    assert middle.is_volume
    for x, a, b in zip((-4, 4), run, run[1:]):
        assert q.continuity(a.triangles, b.triangles, x) < 1e-10
    error, _, _ = q.engagement(middle.triangles, logs[0].triangles, 0, -.46, False)
    assert error == pytest.approx(.009)


def test_canal_sweep_uses_edges_not_just_vertices_or_mast_axis():
    frame = np.concatenate([m.triangles for _, m in q.weave()])
    spar = q.tow_mast(23.8)
    assert spar.is_volume and spar.euler_number == 0
    x = q.PIVOT[0]
    assert not np.any(abs(frame[:, :, 0]-x) <= .09)
    line = q.soffit(frame, x, x)
    height = q.soffit(frame, *spar.bounds[:, 0])
    assert line-height == pytest.approx(.09*.28)
    assert height < spar.bounds[1, 1] < line
    # Bracket first touch with two actual rotations about the bored heel.
    assert q.tow_mast(23.722).bounds[1, 1] < height < q.tow_mast(23.723).bounds[1, 1]


def test_needles_supported_at_every_bent_and_road_has_no_pitch_steps():
    pieces = list(q.carriageway())
    needles = [m for r, m in pieces if r == 'needle']
    bearers = [m for r, m in pieces if r == 'stringer']
    assert len(needles) == 17 and len(bearers) == 16*17
    for i, x in enumerate(q.BENTS):
        beam = needles[i]
        assert beam.is_volume
        if abs(x) <= 12:
            feet = [m for r, m in pieces if r == 'prop' and abs(m.bounds[:, 0].mean()-x) < .15]
            assert len(feet) == (11 if x in (-8, 0, 8) else 12 if x in (-4, 4) else 23)
            np.testing.assert_allclose([m.bounds[1, 1] for m in feet], beam.bounds[0, 1])
        if 0 < i < 16:
            a, b = bearers[17*i-1], bearers[17*(i+1)-1]
            np.testing.assert_allclose(a.vertices[4:], b.vertices[:4])


def test_woven_blind_cords_are_continuous_and_switch_sides():
    blind = list(q.screen(0, 0, 0))
    assert len(blind) == 45+12
    for _, cord in blind[-12:]:
        assert cord.is_volume and cord.body_count == 1
        rings = cord.vertices.reshape(45, 2, 4, 3)
        z = rings[..., 2].mean(axis=(1, 2))
        np.testing.assert_allclose(z[1:], -z[:-1])
        np.testing.assert_allclose(abs(rings[..., 2]).min(axis=(1, 2)), .006)


def test_panel_registry_and_traffic():
    assert builder('kaifeng_hongqiao') is q.members
    count = Counter(r for r, _ in q.members())
    assert count['three'] == 36 and count['four'] == 44 and count['lock'] == 5
    assert count['bed'] == count['sill'] == 2 and count['prop'] == 241
    assert count['mast'] == count['axle'] == 1 and count['deck'] == 192
    assert count['clay'] == 120 and count.total() > 10000
