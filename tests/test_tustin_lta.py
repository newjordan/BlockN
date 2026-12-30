from collections import Counter
from itertools import product

import numpy as np
import pytest

from core.architecture import tustin_lta as g
from core.architecture.timber_monuments import builder


def vertices(parts, key):
    return [m.vertices for k, m in parts if k == key]


@pytest.fixture(scope='module', params=[0., -g.DEPTH])
def run(request):
    parts = list(g.stringer(request.param))
    for k, m in parts:
        assert m.is_volume and m.body_count == 1 and m.area_faces.min() > 1e-9
        if k in ('ring', 'bolt'):
            assert m.euler_number == 2  # the split is open through both faces
        else:
            assert m.euler_number == (0 if len(m.vertices) == 80 else -2)
    return [vertices(parts, k) for k in ('chord', 'fish', 'ring', 'bolt')]


def test_two_cuts_per_ring_and_real_clearance_under_both_clamps(run):
    assert list(map(len, run)) == [20, 19, 38, 38]
    fit = g.splice_fit(*run)
    for a, target in zip(fit, [.001, .001, .001, .0025, .018, .004, 0.]):
        np.testing.assert_allclose(a, target, atol=1e-12)
    with pytest.raises(ValueError, match='incomplete'):
        g.splice_fit(*run[:2], run[2][1:], run[3])


@pytest.mark.parametrize('piece,axis', list(product(range(4), range(3))))
def test_slip_one_part_not_the_assembly(run, piece, axis):
    stock = [a.copy() for a in run]
    stock[piece][7] = stock[piece][7]+np.eye(3)[axis]*.006
    result = g.splice_fit(*stock)
    if axis < 2:
        assert min(result.wall.min(), result.bore.min()) < -.003
    elif piece == 3:
        assert result.clamp_error.max() == pytest.approx(.006)
    else:
        assert min(result.floor.min(), -result.clamp_error.max()) < -.0049


@pytest.mark.parametrize('piece', [0, 1])
def test_oversize_island_passes_bolt_and_outside_diameter_but_binds_ring(run, piece):
    stock = [a.copy() for a in run]
    damaged = stock[piece][0] = stock[piece][0].copy()
    # Grow the boss by 1.5 mm, without touching either lip of the drill.
    contours = damaged[-72:].reshape(6, 12, 3)
    boss = contours[2:4, :, :2]
    boss += (boss-boss.mean(axis=1, keepdims=True))*.0015/.044
    fit = g.splice_fit(*stock)
    assert fit.boss.min() == pytest.approx(-.0005)
    assert sum(fit.boss < 0) == 1
    assert fit.wall.min() == pytest.approx(.001)
    assert fit.bore.min() == pytest.approx(.0025)
    assert fit.clamp_error.max() < 1e-12


def test_buried_high_spot_under_fish(run):
    chords, fish, bands, bolts = run
    plate = fish[4].copy()
    plate[-72:].reshape(6, 12, 3)[4, 3, 2] -= .003
    f = g.splice_fit(chords, fish[:4]+[plate]+fish[5:], bands, bolts)
    assert f.floor[9] == pytest.approx(-.002)
    assert f.clamp_error.max() < 1e-12
    assert f.bite.min() == pytest.approx(.018)


@pytest.mark.parametrize('split', [.001, .004, .012])
def test_steel_lost_to_split(split):
    band, bolt = g.iron(split)
    assert band.is_volume and bolt.is_volume and band.euler_number == 2
    full = 12*np.tan(np.pi/12)*(.051**2-.045**2)
    assert band.volume == pytest.approx(.036*(full-split*.006))
    with pytest.raises(ValueError, match='split'):
        g.iron(0.)


@pytest.fixture(scope='module', params=g.SIDES)
def seat(request):
    s = request.param
    bed = g.sleeper(s)
    ends = [vertices(g.stringer(d), 'chord')[0 if s < 0 else -1] for d in (0, -g.DEPTH)]
    assert bed.is_volume and bed.euler_number == 2
    return s, bed.vertices, *ends


def test_heel_beds_are_flat_but_not_vertically_demountable(seat):
    side = seat[0]
    err, area, end, shift = g.heel_fit(*seat)
    assert err < 1e-12 and end == pytest.approx(.30)
    assert area == pytest.approx(2*.24*.40/abs(g.N[0, 0]))
    assert shift == pytest.approx(-side*.07160206564)


@pytest.mark.parametrize('piece,axis', list(product(range(1, 4), range(3))))
def test_toe_or_bed_slip(seat, piece, axis):
    parts = list(seat)
    parts[piece] = parts[piece]+np.eye(3)[axis]*.007
    err, _, reserve, _ = g.heel_fit(*parts)
    if axis == 2:
        assert reserve == pytest.approx(.293)
    else:
        assert err >= .00699


def test_pair_of_bottom_witnesses_misses_wrong_rake(seat):
    side, sill, outer, inner = seat
    cut = sill.copy()
    cut[[3, 15], 0] += .013
    err, area, *_ = g.heel_fit(side, cut, outer, inner)
    assert err == pytest.approx(.013)
    assert area == pytest.approx(g.heel_fit(*seat)[1])


@pytest.mark.parametrize('side,lane', list(product(g.SIDES, range(3))))
def test_stacked_lanes_return_along_same_guides(side, lane):
    blade = vertices(g.leaf(), 'shoe')[0]
    start, dx = g.travel(lane, side)
    rails = [g.cheek(s).vertices for s in g.SIDES]
    for x, motion in ((start, dx), (start+dx, -dx)):
        r = g.sweep(blade+[x, 0, 0], rails, motion)
        assert r.gap == pytest.approx(.008) and r.overlap == pytest.approx(.390)
        assert r.first == np.inf and r.last == -np.inf
    with pytest.raises(ValueError, match='off guide'):
        g.sweep(blade+[x, 0, 0], rails, side*15)
    with pytest.raises(ValueError, match='below guide'):
        g.sweep(blade+[x, -.40, 0], rails, motion)


@pytest.mark.parametrize('side,lip', list(product(g.SIDES, repeat=2)))
def test_short_pinch_missed_even_by_101_uniform_door_poses(side, lip):
    x, dx = g.travel(0, side)
    blade = vertices(g.leaf(), 'shoe')[1]+[x, 0., 0.]
    u = blade[:, 0].mean()+dx*.405
    ramp = [(-g.RUN, .108), (u-.022, .108), (u, .096), (u+.022, .108), (g.RUN, .108)]
    cheeks = [g.cheek(s, ramp if s == lip else None) for s in g.SIDES]
    assert all(m.is_volume for m in cheeks)
    rail = [m.vertices for m in cheeks]
    assert min(g.sweep(blade+[dx*t, 0, 0], rail, 0).gap for t in np.linspace(0, 1, 101)) > .00799
    r = g.sweep(blade, rail, dx)
    assert r.gap == pytest.approx(-.004)
    half = (.105+.022/3)/abs(dx)
    assert (r.first, r.last) == pytest.approx((.405-half, .405+half))
    reverse = g.sweep(blade+[dx, 0, 0], rail, -dx)
    assert (reverse.first, reverse.last) == pytest.approx((1-r.last, 1-r.first))


def test_thin_fan_has_same_diagonal_on_both_skins():
    panels = vertices(g.end_frame(), 'fan')
    assert len(panels) == 60
    for v in panels:
        bed, roof = v[[0, 1, 5, 4]], v[[3, 2, 6, 7]]
        for face in ([0, 1, 2], [0, 2, 3]):
            a, b, c = bed[face]
            n = np.cross(b-a, c-a)
            assert ((roof[face]-bed[face]) @ n < 0).all()


def test_stream_and_schedule():
    assert builder('tustin_lta') is g.members
    plan = list(g.schedule())
    np.testing.assert_allclose([z for _, z in plan], np.arange(-50, 51)*10*g.FT, atol=1e-10)
    counts = Counter(k for kit, _ in plan for k, _ in kit)
    for part in (g.doors(0.), g.doors(1.), g.end_frame(), g.end_frame()):
        counts.update(k for k, _ in part)
    assert counts['sleeper'] == 102 and counts['post'] == 51*19
    assert counts['ring'] == counts['bolt'] == 2*counts['fish'] == 3876
    assert counts['wheel'] == 48 and counts['shoe'] == 24 and counts['guide'] == 12
    assert counts['purlin'] == 3000 and counts.total() == 31293


def test_webs_fitted_between_true_offset_lines_not_centres():
    for i, web in enumerate(vertices(g._truss(), 'web')):
        d = (web[:, :2]-g.P[i]) @ g.N[i]
        assert (min(d), max(d)) == pytest.approx((g.FLANGE-g.DEPTH, -g.FLANGE))
        # Two complete end faces, not just corner touches.
        for level in (min(d), max(d)):
            assert np.isclose(d, level).sum() == 4


@pytest.fixture(scope='module', params=[False, True], ids=['K', 'X'])
def bridging(request):
    kit = list(g.bay(request.param))
    ribs = vertices(g.stringer(0.), 'chord')
    panels = range(g.PANELS) if request.param else g.K_PANELS
    count = 4 if request.param else 3
    feet = vertices(kit, 'cleat')
    braces = vertices(kit, 'wind')
    assert len(feet) == count*len(panels) and len(braces) == 2*len(panels)
    for j, i in enumerate(panels):
        panel = (ribs[i]-[0, 0, g.BAY/2], ribs[i]+[0, 0, g.BAY/2],
                 np.array(feet[count*j:count*(j+1)]), np.array(braces[2*j:2*j+2]))
        fit = g.wind_fit(*panel)
        np.testing.assert_allclose(fit.lap, np.full(count, .28*.16))
        assert fit.gap < 1.e-12 and fit.margin == pytest.approx(.028)
        assert fit.separation == pytest.approx(.004)
    return i, panel


def test_line_contact_at_arris_is_not_a_cleat_lap(bridging):
    i, (a, b, stock, braces) = bridging
    feet = stock.copy()
    feet[0, [2, 3, 6, 7], :2] -= .16*g.N[i]
    result = g.wind_fit(a, b, feet, braces)
    assert result.lap[0] < 1.e-12 and result.gap < 1.e-12 and result.margin > .027
    np.testing.assert_allclose(result.lap[1:], .0448)


def test_layers_can_collide_with_both_ends_fully_on_their_pads(bridging):
    i, (a, b, feet, stock) = bridging
    braces = stock.copy()
    braces[0, :, :2] -= .006*g.N[i]
    fit = g.wind_fit(a, b, feet, braces)
    assert fit.separation == pytest.approx(-.002)
    assert fit.margin > .027 and fit.gap < 1.e-12


@pytest.mark.parametrize('axis', range(3))
def test_wind_panel_slip(bridging, axis):
    i, (a, b, stock, braces) = bridging
    feet = stock.copy()
    feet[-1] += .072*np.eye(3)[axis]
    fit = g.wind_fit(a, b, feet, braces)
    if axis == 2:
        assert fit.gap == pytest.approx(.072)
    else:
        assert fit.lap[-1] == pytest.approx(.28*(.16+.072*g.N[i, axis]))
        assert abs(fit.lap[-1]-.0448) > .001
    feet[0, :, :2] -= .24*g.T[i]
    with pytest.raises(ValueError, match='splice zone'):
        g.wind_fit(a, b, feet, braces)


def test_leaf_can_clear_guides_but_lose_its_rail():
    stock = list(g.doors(1.))
    guide = vertices(stock, 'guide')[:2]
    shoe = vertices(stock, 'shoe')[3]
    wheel = vertices(stock, 'wheel')[7]
    track = vertices(stock, 'track')[0].copy()
    assert g.sweep(shoe, guide, -g.travel(0, 1)[1]).gap > .00799
    assert wheel[:, 1].min() == pytest.approx(track[:, 1].max())
    track[:, 2] += .14
    assert track[:, 2].min() > wheel[:, 2].max()
