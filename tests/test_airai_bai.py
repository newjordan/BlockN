from collections import Counter
from itertools import product

import numpy as np
import pytest

from core.architecture import airai_bai as b
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module')
def frame():
    return [mesh for _, mesh in b.frame()]


def check_heel(tie, post, leg, *bands):
    error, areas = b.bearing(tie, post, leg)
    assert error < 1e-10
    np.testing.assert_allclose(areas, [.32*.28]*2+[.14*.28]*2)
    eye = b.throat(tie, leg)
    assert len(bands) == 4 and b.separation(bands) > .00299
    for band in bands:
        error, clear, turns = b.binding(eye, band)
        assert turns == pytest.approx(1.) and clear > .00349 and error < 1e-10


def test_both_shoulders_and_material_removed(frame):
    tie = frame[0]
    for m in frame:
        assert m.is_volume and m.body_count == 1 and m.area_faces.min() > 0
    assert [m.euler_number for m in frame] == [-2]+[2, 0, 0, 0, 0, 0]*2
    # Two blind sockets, two carving recesses and two eyes including the bevels.
    socket = .20*.16*.12
    eye = .08*(.06*.28+.03**2)
    assert tie.volume == pytest.approx(5.48*.42*.28-2*(socket+4.42*.30*.03+eye))
    for sign, index in [(1, 1), (-1, 7)]:
        post, leg, *bands = frame[index:index+6]
        assert post.volume == pytest.approx(.32*.28*2.10+socket)
        assert leg.volume == pytest.approx((3.12*.66-.14*.42/2)*.28-eye)
        check_heel(tie.triangles, *(m.triangles*[sign, 1, sign] for m in (post, leg, *bands)))


@pytest.mark.parametrize('stock,axis', list(product(range(7), range(3))))
def test_five_mm_slip_of_any_joint_member(frame, stock, axis):
    t = [m.triangles for m in frame[:7]]
    t[stock] = t[stock]+.005*np.eye(3)[axis]
    with pytest.raises(AssertionError):
        check_heel(*t)


@pytest.mark.parametrize('thickness', [.01, .019, .035])
def test_inner_circuit_is_independent_of_fibre_gauge(frame, thickness):
    eye = b.throat(frame[0].triangles, frame[2].triangles)
    band = b.coir(2.66, thickness)
    assert band.is_volume and band.euler_number == 0
    assert b.binding(eye, band.triangles) == pytest.approx((0., .032, 1.))
    # Parallel offset of an octagon: perimeter strip plus eight corner wedges.
    perimeter = 4*(.22+np.sqrt(2)*.03)
    assert band.volume == pytest.approx(.016*thickness*(perimeter+8*thickness*np.tan(np.pi/8)))


def test_closed_slack_loop_still_threads_both_eyes(frame):
    eye = b.throat(frame[0].triangles, frame[2].triangles)
    belt = frame[3].copy()
    y = belt.vertices[:, 1]
    y[y > b.BED] += .009
    assert belt.is_volume and belt.euler_number == 0
    error, margin, winding = b.binding(eye, belt.triangles)
    assert winding == pytest.approx(1) and margin > .003
    assert error == pytest.approx(.009)


def test_overcut_bell_mouth_loses_only_diagonal_contact(frame):
    tie, post, leg, belt = frame[:4]
    leg = leg.copy()
    v = leg.vertices
    # Remove 6 mm just at one mouth. Through gauge and horizontal seat unchanged.
    corner = np.isclose(v[:, 1], b.BED+.11) & np.isclose(v[:, 2], .14)
    assert corner.sum() == 2
    v[corner, 1] -= .006
    assert leg.is_volume
    assert b.bearing(tie.triangles, post.triangles, leg.triangles)[0] < 1e-10
    error, margin, turns = b.binding(b.throat(tie.triangles, leg.triangles), belt.triangles)
    assert turns == pytest.approx(1) and margin > .003
    assert error == pytest.approx(.006/np.sqrt(2))


def test_band_centre_fits_but_one_edge_is_outside_the_bore(frame):
    eye = b.throat(frame[0].triangles, frame[2].triangles)
    belt = b.coir(2.696)
    error, margin, turns = b.binding(eye, belt.triangles)
    assert eye[1] < belt.centroid[0] < eye[2] and error < 1e-10
    assert turns == pytest.approx(1) and margin == pytest.approx(-.004)


def test_full_gable_stock_balance_and_rakes():
    boards = [b.gable_board(i) for i in range(20)]
    assert sum(m.volume for m in boards) == pytest.approx(.5*5.2*7.8*.08)
    for m in boards:
        assert m.is_volume and m.euler_number == 2 and m.body_count == 1
        np.testing.assert_allclose(m.vertices[:, 1], b.soffit(m.vertices[:, 0]))
    for i, (lower, upper) in enumerate(zip(boards, boards[1:]), 1):
        height = b.BED+b.COURSE*i
        error, drop, contact = b.lap(lower.triangles, upper.triangles, height)
        assert error < 1e-10 and drop == pytest.approx(.072)
        assert contact == pytest.approx(2*b.width(height)*.072)


@pytest.mark.parametrize('index,axis', list(product([0, 1, 9, 18, 19], range(3))))
def test_displaced_strake_opens_the_seam_even_at_the_apex(index, axis):
    i = max(1, index)
    pair = [b.gable_board(j).triangles.copy() for j in (i-1, i)]
    pair[int(index != 0)] += .007*np.eye(3)[axis]
    assert b.lap(*pair, b.BED+i*b.COURSE)[0] == pytest.approx(.007)


def test_backwards_weather_lap_still_registers():
    a, c = [b.gable_board(j).triangles[:, ::-1]*[1, 1, -1] for j in (6, 7)]
    error, drop, _ = b.lap(a, c, b.BED+7*b.COURSE)
    assert error < 1e-10 and drop == pytest.approx(-.072)


def test_hidden_rebate_damage_without_a_change_of_silhouette():
    a, c = b.gable_board(5), b.gable_board(6)
    y = b.BED+6*b.COURSE
    outer = c.vertices[:, 2] != 0
    before = c.vertices[outer].copy()
    c.vertices[~outer & (c.vertices[:, 1] < y+.06), 2] += .009
    assert c.is_volume
    np.testing.assert_array_equal(before, c.vertices[outer])
    assert b.lap(a.triangles, c.triangles, y)[0] == pytest.approx(.009)


@pytest.fixture(scope='module')
def slopes():
    tiles = [m.triangles for r, m in b.roof() if r in b.PALM and len(m.faces) == 12]
    return np.array(tiles).reshape(40, 144, 2, 12, 3, 3)


def test_full_overlap_survives_stagger_but_not_a_lifted_tip(slopes):
    a = slopes[:, :, 0]
    np.testing.assert_allclose(a, slopes[:, :, 1]*[-1, 1, -1])
    seams, spread, cover, area = b.thatch_laps(a)
    assert seams < 1e-10 and spread < 1e-10
    assert .058 < cover < .059 and 54 < area < 55
    damaged = a[:2].copy()
    t = damaged[0, 72]
    t[t[:, :, 0] > .13, 1] += .012
    seams, spread, _, _ = b.thatch_laps(damaged)
    assert seams < 1e-10 and spread == pytest.approx(.012)


def test_airai_registry_and_schedule():
    assert builder('airai_bai') is b.members
    counts = Counter(r for r, m in b.members())
    assert counts['tie'] == 11 and counts['post'] == counts['rafter'] == 22
    assert counts['fibre'] == counts['coir'] == 44
    assert counts['gable'] == 40 and counts['collar'] == 18
    assert counts['lath'] == 960 and counts.total() > 14000
