from collections import Counter
from itertools import product
from math import pi, sin, tan

import numpy as np
import pytest

from core.architecture import umgungundlovu_ilawu as g
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module', params=[g.ILAWU, g.HOUSE])
def weave(request):
    h = request.param
    rib = g.rib(h)
    assert rib.is_volume and rib.euler_number == 2
    rods = [rib.triangles @ g.spin((i+.5)*h.pitch) for i in range(h.count)]
    ties = [next(g.switch(h, j)) for j in range(h.open_rows, h.steps)]
    assert all(t.is_volume and t.euler_number == 0 and t.body_count == 1 for t in ties)
    return h, rods, [t.triangles for t in ties]


def test_contact_and_link_are_independent_observations(weave):
    h, rods, ties = weave
    error, area, reserve, side = g.crossing(rods, ties)
    assert error.max() < 1e-12
    np.testing.assert_allclose(area, .052*.050)
    np.testing.assert_allclose(reserve, .016)
    expected = (-1)**(np.indices(side.shape).sum(axis=0)+h.open_rows)
    np.testing.assert_array_equal(side, expected)
    np.testing.assert_array_equal(g.links(rods, ties), expected)


@pytest.mark.parametrize('thickness', [.010, .013, .016])
def test_last_course_before_the_plug(weave, thickness):
    h, rods, _ = weave
    top = next(g.switch(h, h.steps-1, thickness=thickness))
    assert top.is_volume and top.euler_number == 0
    assert g.crossing(rods, [top.triangles])[0].max() < 1.e-12
    assert (abs(g.links(rods, [top.triangles])) == 1).all()
    with pytest.raises(ValueError):
        next(g.switch(h, 3, thickness=.017))


@pytest.mark.parametrize('rib', [0, 3, -1])
def test_wrong_thread_seats_everywhere_but_loses_two_links_including_wrap(weave, rib):
    h, rods, _ = weave
    m = next(g.switch(h, h.steps-1, flip=[rib%h.count]))
    assert m.is_volume and m.euler_number == 0
    error, area, reserve, _ = g.crossing(rods, [m.triangles])
    assert error.max() < 1e-12 and reserve.min() > .01599
    assert area.sum() == pytest.approx(h.count*.0026)
    links = g.links(rods, [m.triangles])[0]
    assert set(np.flatnonzero(links == 0)) == {rib%h.count, (rib-1)%h.count}
    assert abs(links).sum() == h.count-2


@pytest.mark.parametrize('shift', [-.005, .005])
@pytest.mark.parametrize('moving', ['rib', 'switch'])
def test_radial_slip_preserves_linkage_not_fit(weave, shift, moving):
    h, rods, ties = weave
    a = (h.steps-1)*h.rise
    d = np.array([0., sin(a), np.cos(a)]) @ g.spin(h.pitch/2)*shift
    original = g.links(rods, ties[-1:])
    bent = [rods[0]+d, *rods[1:]] if moving == 'rib' else rods
    bands = [ties[-1]+d] if moving == 'switch' else ties[-1:]
    assert g.crossing(bent, bands)[0][0, 0] == pytest.approx(.005)
    np.testing.assert_array_equal(g.links(bent, bands), original)


def test_free_edge_slip_without_normal_gap(weave):
    h, rods, ties = weave
    dx = [.018, 0., 0.] @ g.spin(h.pitch/2)
    error, _, reserve, _ = g.crossing([rods[0]+dx, *rods[1:]], ties)
    assert error.max() < 1e-12
    np.testing.assert_allclose(reserve[:, 0], -.002)


def test_sheared_outer_edge_no_movement_of_centre_curve(weave):
    h, rods, ties = weave
    b = next(g.switch(h, h.steps-1))
    rings = b.vertices.reshape(-1, 4, 3)
    # Shift opposite edges in opposite directions at a single land.
    a = (h.steps-1)*h.rise
    d = np.array([0., sin(a), np.cos(a)]) @ g.spin(h.pitch/2)*.004
    rings[1, [0, 3]] += d
    rings[1, [1, 2]] -= d
    assert b.is_volume
    np.testing.assert_array_equal(g.links(rods, [b.triangles]), g.links(rods, ties[-1:]))
    assert g.crossing(rods, [b.triangles])[0][0, 0] == pytest.approx(.008)


@pytest.mark.parametrize('j', [5, 8])
def test_fork_full_width_and_two_bevels(j):
    post, _, _ = g.fork(j)
    assert post.is_volume and post.euler_number == 2 and post.body_count == 1
    assert g.fork_fit(g.rib(g.ILAWU).triangles, post.triangles, j) == pytest.approx(
        (0., .052*.16/sin(j*pi/20)))


@pytest.mark.parametrize('j,axis,member', list(product([5, 8], range(3), range(2))))
def test_scribed_head_registration(j, axis, member):
    stock = [g.rib(g.ILAWU).triangles, g.fork(j)[0].triangles]
    stock[member] = stock[member]+np.eye(3)[axis]*.007
    assert g.fork_fit(*stock, j)[0] > .002


def test_one_ear_undercut_preserves_central_flat():
    post, y, z = g.fork(5)
    x, v, w = post.vertices.T
    edge = np.flatnonzero((x == g.WIDTH) & (v > y-.23) & (w > z))
    v[edge[v[edge].argmin()]] -= .006
    assert post.is_volume
    assert g.fork_fit(g.rib(g.ILAWU).triangles, post.triangles, 5) == pytest.approx(
        (.006, .16*.052*np.sqrt(2)))


@pytest.mark.parametrize('h', [g.ILAWU, g.HOUSE])
def test_lapped_courses_cover_on_the_slope_not_on_the_bias(h):
    run = [g.shoe(h, j) for j in range(h.steps)]
    assert all(m.is_volume and m.euler_number == 2 for m in run)
    for m in run:
        x, _, z = m.vertices.T
        x[:] = (x+2)*z*tan(h.pitch/2)/3
    err, cover, contact = g.weather([m.triangles for m in run])
    assert err.max() < 1e-12
    np.testing.assert_allclose(cover, .104)
    assert np.all(np.diff(contact) < 0)


@pytest.mark.parametrize('offset', [-.006, .006])
def test_peel_a_buried_toe_without_altering_outer_butt(offset):
    heel, tip = [g.shoe(g.ILAWU, j) for j in (0, 1)]
    x, y, z = tip.vertices.T
    buried = np.isclose(z, 5.124) & (x > 0) & (y < .32)
    assert buried.sum() == 1
    z[buried] += offset
    assert tip.is_volume
    err, cover, _ = g.weather([heel.triangles, tip.triangles])
    assert err[0] == pytest.approx(.006) and cover[0] == pytest.approx(.104)


@pytest.fixture(scope='module')
def bows():
    return [m.triangles for k, m in g.porch() if k == 'bow']


@pytest.mark.parametrize('index,dx', list(product(range(3), [-.024, .024])))
def test_plug_caught_by_a_single_offset_hoop_despite_equal_bores(bows, index, dx):
    moved = list(bows)
    moved[index] = moved[index]+[dx, 0., 0.]
    for hoop in moved:
        assert g.gauge([hoop])[2] == pytest.approx(.300)
    x, _, r = g.gauge(moved)
    assert x == pytest.approx(dx/2) and 2*r == pytest.approx(.576)


def test_both_rims_of_each_portal_count(bows):
    twisted = g.tunnel(.3, .346, .057, .131, -.18)
    x, _, z = twisted.vertices.T
    x += (z-.094)*.01/.037
    assert twisted.is_volume
    # The opening on the centre plane remains exactly concentric.
    assert 2*g.gauge([bows[0], twisted.triangles, bows[2]])[2] == pytest.approx(.58)
    with pytest.raises(ValueError, match='blocked'):
        g.gauge([bows[0], bows[1]+[.61, 0., 0.]])


def test_registry_schedule_and_spacing():
    assert builder('umgungundlovu_ilawu') is g.members
    centres = np.array([[x, z] for x, z, _, _ in g.wards()])
    distances = np.linalg.norm(centres[:, None]-centres, axis=2)
    assert distances[np.triu_indices(len(centres), 1)].min() > 6.24
    count = Counter(k for k, _ in g.members())
    assert count['prop'] == 22 and count['plug'] == 31 and count['tuft'] == 30
    assert count['bow'] == 99 and count['sapling'] == 576 and count['switch'] == 158
    assert sum(count[k] for k in g.GRASS) == 19328 and count.total() > 23000
