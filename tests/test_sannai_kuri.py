from collections import Counter
from itertools import product

import numpy as np
import pytest

from core.architecture import sannai_kuri as g
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module')
def joint():
    jaw = g.jaw().triangles
    return g.trunk().triangles-[0, 4.1, 0], g.ledger().triangles, [jaw*[-1, 1, -1], jaw]


def test_chestnut_balance(joint):
    p, beam, bars = joint
    # Integrate trapezoids along the uncut cross section and subtract six
    # chordal gains. Include the small frustum at the top.
    z = np.array([0., .112, .226, .32, .395, .454, .487, .50])
    w = np.sqrt(.503**2-z*z)
    strips = np.diff(z)*(w[1:]+w[:-1])
    gain = strips[3:].sum()
    trunk = g.trunk()
    full = 2*strips.sum()*(16.41+.2*(1+.71+.71**2)/3.)
    assert trunk.volume == pytest.approx(full-6*gain*g.H)
    assert g.housing(p, beam, bars[1]) == pytest.approx((0., gain, 5.32-w[3]))
    for m in (trunk, g.ledger(), g.jaw(), g.puncheon(), g.puncheon(4.91), g.ladder()):
        assert m.euler_number == 2 and m.is_volume and m.body_count == 1


@pytest.mark.parametrize('member,axis', [(0, 1), (0, 2), (1, 1), (1, 2), (2, 2)])
def test_gain_or_jaw_moves_normal_to_contact(joint, member, axis):
    p, beam, bars = joint
    stock = [p, beam, bars[1]]
    stock[member] = stock[member]+.006*np.eye(3)[axis]
    assert g.housing(*stock)[0] == pytest.approx(.006)


def test_axial_shift_is_not_loss_of_seating_until_end_reserve_spent(joint):
    p, beam, bars = joint
    err, _, reserve = g.housing(p, beam+[-4.2, 0., 0.], bars[1])
    assert err < 1e-12 and reserve == pytest.approx(.731916246)
    assert g.housing(p, beam+[-4.94, 0, 0], bars[1])[2] < -.008


@pytest.mark.parametrize('w', [.012, .023, .035])
def test_cinch_is_mitred_closed_and_captured(joint, w):
    p, _, bars = joint
    strap = g.turn(w)
    assert strap.is_volume and strap.euler_number == 0 and strap.body_count == 1
    for h in g.BANDS:
        err, length, winding, margin = g.binding(p, bars, strap.triangles+[0, h, 0])
        assert err < 1e-12 and length == pytest.approx(3.681536445)
        assert winding == pytest.approx(1.) and margin >= .061-1e-10
    with pytest.raises(ValueError):
        g.turn(.05)


@pytest.mark.parametrize('member,axis', list(product(range(4), [0, 2])))
def test_shift_at_either_jaw_bole_or_cinch(joint, member, axis):
    p, _, bars = joint
    stock = [p, *bars, g.turn().triangles+[0, .14, 0]]
    stock[member] = stock[member]+.006*np.eye(3)[axis]
    error, _, winding, _ = g.binding(stock[0], stock[1:3], stock[-1])
    assert error > .002 and winding == pytest.approx(1.)


def test_twisted_turn_keeps_perimeter_winding_and_midline(joint):
    p, _, bars = joint
    loop = g.turn()
    x, y, z = loop.vertices.T
    z += .006*y/.029
    assert loop.is_volume
    # Equal and opposite displacements at the two rims cancel at mid-height.
    assert g.binding(p, bars, loop.triangles+[0, .14, 0]) == pytest.approx(
        (.006, 3.681536445, 1., .131))


def test_top_turn_slips_over_end_while_its_centre_is_still_captured(joint):
    p, _, bars = joint
    loop = g.turn().triangles+[0, .284, 0]
    error, length, winding, margin = g.binding(p, bars, loop)
    assert error > .20 and margin == pytest.approx(-.013)
    assert length == pytest.approx(3.681536445) and winding == pytest.approx(1.)


@pytest.fixture(scope='module')
def beams():
    return [g.ledger().triangles*[s, 1, s]+[0, 0, z] for z, s in g.SEATS]


@pytest.mark.parametrize('end', [2.92, 4.91])
def test_four_housings_and_recoverable_waste(end, beams):
    slab = g.puncheon(end)
    # Upper trapezoid plus the belly between the four cuts.
    lower = .04*(.042+.038)+.038*(.038+.027)+.029*(.027+.016)
    expected = (end+2.92)*.234*.10 + (end+2.92-4*.235)*lower
    assert slab.volume == pytest.approx(expected)
    fit = g.bedding(slab.triangles, beams)
    np.testing.assert_allclose(fit, [[0., .04066, .04066]]*4, atol=1e-12)


@pytest.mark.parametrize('i,dy', list(product(range(5), [-.005, .005])))
def test_each_bearer_or_split_log_can_lose_its_bed(beams, i, dy):
    stock = [g.puncheon().triangles, *beams]
    stock[i] = stock[i]+[0, dy, 0]
    gap, plan, contact = g.bedding(stock[0], stock[1:]).T
    assert gap.max() == pytest.approx(.005)
    assert plan.sum() == pytest.approx(4*.04066)
    assert contact.sum() == pytest.approx(.04066*(3 if i else 0))


@pytest.mark.parametrize('shift', [-.010, .010])
def test_only_two_pads_lose_plan_overlap_under_endwise_slide(beams, shift):
    _, plan, fit = g.bedding(g.puncheon().triangles+[0, 0, shift], beams).T
    assert sorted(plan) == pytest.approx([.214*.183]*2+[.04066]*2)
    np.testing.assert_allclose(fit, plan)


@pytest.mark.parametrize('depth', [-.004, .004])
def test_buried_flute_misses_all_corners_and_centreline(beams, depth):
    log = g.puncheon()
    x, y, z = log.vertices.T
    # A 78 mm wide triangular ridge or hollow, on just one side of the axis.
    damaged = np.isclose(x, .04) & (y == 0.) & (z > 2.4) & (z < 2.7)
    assert damaged.sum() == 2
    y[damaged] += depth
    assert log.is_volume
    gap, plan, contact = g.bedding(log.triangles, beams, .0005).T
    assert gap == pytest.approx([0., 0., 0., .004])
    assert plan == pytest.approx([.04066]*4)
    # 7/8 of the ramp is beyond the feeler in either direction.
    assert (plan-contact).sum() == pytest.approx(.078*.19*7/8)


@pytest.mark.parametrize('side,axis,member', list(product(g.SIGNS, range(3), range(2))))
def test_cross_log_registration_at_either_post(side, axis, member):
    stock = [g.standard().triangles, g.collar().triangles-[0, 0, side*2.24]]
    assert g.shoulder(*stock) == pytest.approx((0., .08921658506))
    stock[member] = stock[member]+.007*np.eye(3)[axis]
    assert g.shoulder(*stock)[0] == pytest.approx(.007)


def test_widening_only_bottom_of_one_mortise():
    beam = g.collar()
    x, y, z = beam.vertices.T
    mouth = (y == g.SILL) & (x == .10) & (z > 2.) & (z < 2.4)
    assert mouth.sum() == 2
    x[mouth] += .008
    assert beam.is_volume and beam.euler_number == -2
    assert g.shoulder(g.standard().triangles, beam.triangles-[0, 0, 2.24])[0] == pytest.approx(.008)


def test_schedule_and_registry():
    assert builder('sannai_kuri') is g.members
    schedule = Counter(role for role, _ in g.members())
    assert schedule['kuri'] == 6 and schedule['ledger'] == 12
    assert schedule['jaw'] == 36 and schedule['cinch'] == 108
    assert schedule['split'] == 72 and schedule['climb'] == 3
    assert schedule['standard'] == 20 and schedule['king'] == 10
    assert schedule['porch'] == 4 and schedule['fan'] == 144
    assert schedule.total() > 20000
