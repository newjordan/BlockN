from collections import Counter
from itertools import product

import numpy as np
import pytest

from core.architecture import gwozdziec_cupola as g
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module')
def joint():
    centre = [0, 0, g.R]
    return [g.collar(g.R).triangles-centre, g.hanger().triangles,
            g.key().triangles, g.octagon(True).triangles-centre]


def test_stock_balance_and_topology():
    rod, key = g.hanger(), g.key()
    assert rod.euler_number == 0 and key.euler_number == 2
    assert rod.volume == pytest.approx(.18**2*(g.CAP-9.48)+.44*.18*.16-.18*.096*.09)
    assert key.volume == pytest.approx(.42*.096*.09)
    for z in g.BENTS:
        n = 3 if abs(z) == g.R else 2
        collar = g.collar(z)
        length = (2*g.RIDGE-g.COLLAR-g.CAP)/g.PITCH
        assert collar.euler_number == 2-2*n
        assert collar.volume == pytest.approx((.44*length-n*.18**2)*.36)
    for cardinal in (False, True):
        ring = g.octagon(cardinal)
        assert ring.euler_number == 2-6*cardinal
        assert ring.volume == pytest.approx(.28*(.32*2*g.K*g.R-3*cardinal*.18**2))
    for _, m in g.suspension():
        assert m.is_volume and m.body_count == 1 and m.area_faces.min() > 1e-8


def test_contact_areas_including_both_shaft_orientations():
    for n, x in product(range(0, 8, 2), g.STATIONS):
        p = [x, 0, g.R]
        z = round((p @ g.turn(n))[2], 2)
        beam = g.collar(z).triangles @ g.turn(-n)-p
        fits = g.engagement(beam, g.hanger().triangles, g.key().triangles, g.octagon(True).triangles-p)
        assert max(error for error, _ in fits.values()) < 1e-12
        assert {k: area for k, (_, area) in fits.items()} == pytest.approx(dict(
            shoulders=.26*.18, collar=.72*.36, slot=.72*.28, wings=.24*.096,
            eye=.18*(.096*(1+np.hypot(1, .13))+.18)))


@pytest.mark.parametrize('index,axis', list(product(range(4), range(3))))
def test_five_mm_drift_of_each_hung_joint_member(joint, index, axis):
    moved = joint.copy()
    moved[index] = joint[index]+.005*np.eye(3)[axis]
    fits = g.engagement(*moved)
    assert max(err for err, _ in fits.values()) >= .00499


@pytest.mark.parametrize('slope', [.06, .13, .20])
def test_matched_tapers_release_and_refuse_overdrive(slope):
    r, w = g.hanger(slope).triangles, g.key(slope).triangles
    for pull in (-.009, .0, .04, .10):
        assert g.backoff(r, w, pull) == pytest.approx([pull*slope]*2)
    with pytest.raises(ValueError):
        g.backoff(r, w, .122)


def test_backwards_tusk_seats_both_wings_but_binds_one_jamb(joint):
    beam, rod, _, ring = joint
    key = g.key(-.13).triangles
    fits = g.engagement(beam, rod, key, ring)
    assert fits.pop('eye')[0] >= .0233
    assert max(err for err, _ in fits.values()) < 1e-12
    assert g.backoff(rod, key, 0.) == pytest.approx((-.0234, .0234))


def test_dressed_head_can_lose_one_shoulder_without_enlarging_the_mortise(joint):
    beam, _, key, ring = joint
    rod = g.hanger()
    x, y, _ = rod.vertices.T
    y[(x > .20) & (y == g.CAP)] += .008
    assert rod.is_volume
    fits = g.engagement(beam, rod.triangles, key, ring)
    assert fits.pop('shoulders')[0] >= .00799
    assert max(err for err, _ in fits.values()) < 1e-12


def test_closed_ring_with_wrong_lap_handedness():
    a, b = (g.octagon(k).triangles for k in [True, False])
    assert g.lap(a, b @ g.turn(1)) == pytest.approx((0., .0832))
    assert g.lap(b, a @ g.turn(1)) == pytest.approx((0., -.0832))
    assert g.lap(a, a @ g.turn(1))[0] > .1


@pytest.mark.parametrize('index,axis', list(product(range(8), range(3))))
def test_moved_octagon_piece_opens_both_neighbouring_laps(index, axis):
    a, b = (g.octagon(k).triangles for k in [index%2 == 0, index%2 == 1])
    moved = a @ g.turn(index)+.006*np.eye(3)[axis]
    for x, y in [(b, moved @ g.turn(1-index)), (moved @ g.turn(-index), b @ g.turn(1))]:
        assert g.lap(x, y)[0] == pytest.approx(.006)


def test_buried_split_in_fold_preserves_perimeter_and_net_projected_area():
    a = g.octagon(True)
    x, y, z = a.vertices.T
    interior = np.isclose(x, g.K*z) & np.isclose(y, g.TABLE) & (abs(z-g.R) < .06)
    assert interior.sum() == 2
    y[interior] -= .007
    assert a.is_volume
    diff, area = g.lap(a.triangles, g.octagon(False).triangles @ g.turn(1))
    assert diff >= .00699 and area == pytest.approx(.0832)


@pytest.fixture(scope='module')
def ring():
    return np.concatenate([m.triangles for role, m in g.suspension() if role == 'ring'])


@pytest.mark.parametrize('ray', g.RAYS)
def test_yokes_include_support_across_folded_table(ring, ray):
    t = g.rib(ray, 2).triangles
    for n in range(2):
        assert g.saddle(t, ring @ g.turn(n)) == pytest.approx((0., .32*2*(.018+.012*g.R)))
        assert g.saddle(t+[0, .005, 0], ring @ g.turn(n))[0] == pytest.approx(.005)


def test_unbroken_centreline_misses_edge_of_open_mortise(ring):
    yoke = g.rib(.128, 2).triangles
    # Translate until even the innermost centreline is 12 mm clear of the slot.
    shift = .09+.012-.128*(g.R-.09)
    diff, area = g.saddle(yoke+[shift, 0., 0.], ring)
    # Integrate the missing trapezoid over the full 180 mm mortise depth.
    loss = .18*(.018+.012*g.R-.012-.128*.09)
    assert diff < 1e-12 and area == pytest.approx(.034944-loss)


@pytest.mark.parametrize('index,axis', list(product(range(5), range(3))))
def test_all_sawn_segments_bear_on_full_bevel(index, axis):
    k = max(1, index)
    pair = [g.rib(-.386, i).triangles.copy() for i in [k-1, k]]
    r = g.PROFILE[g.BREAKS[k], 0]
    area = np.hypot(.23, .10)*2*(.018+.012*(r+.05))
    assert g.bevel(*pair, k) == pytest.approx((0., area))
    pair[int(index > 0)] += .004*np.eye(3)[axis]
    assert g.bevel(*pair, k)[0] == pytest.approx(.004)


def test_square_to_octagon_planking_stock():
    # Vertical board thickness keeps volume proportional to plan area even on
    # the steepest slope. Exclude additive polychromy and the solid crown plug.
    boards = [m for _, m in g.gores() if np.ptp(m.vertices[:, 2]) > .12 and
              len(m.vertices) == 8 and m.volume > .0005]
    top = g.PROFILE[0, 0]
    assert sum(m.volume for m in boards) == pytest.approx(.04*g.K*(36-top**2))
    _, corner = next(g.pendentive())
    assert 4*corner.volume+.04*g.K*36*8 == pytest.approx(.04*144)


def test_gwozdziec_registry_and_schedule():
    assert builder('gwozdziec_cupola') is g.members
    counts = Counter(role for role, _ in g.members())
    assert counts['collar'] == 5 and counts['principal'] == 10
    assert counts['hanger'] == counts['key'] == 12
    assert counts['ring'] == 8 and counts['yoke'] == 32 and counts['rib'] == 128
    assert counts['pane'] == 20 and counts['lath'] == 200
    assert sum(counts[r] for r in set(g.SHINGLES)) == 13816
    assert counts.total() > 21000
