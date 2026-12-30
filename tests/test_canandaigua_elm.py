from collections import Counter
from itertools import product
from math import cos, pi, sin, tan

import numpy as np
import pytest

from core.architecture import canandaigua_elm as elm, projection
from core.architecture.timber_monuments import builder


SIGNS = (-1, 1)


def corner(vertices, *p):
    assert np.linalg.norm(vertices-p, axis=1).min() < 1e-8


def local(mesh, k, h=0, z=0):
    """Resolve against the original setting-out circle, not a fitted bound."""
    a = k*pi/20
    basis = [[cos(a), sin(a), 0], [-sin(a), cos(a), 0], [0, 0, 1]]
    return (mesh.vertices-[0, h or 3, z]) @ basis - [0, 3, 0]


def fit_bow(parts, w):
    west, east, *ties = parts
    for pole, s in zip((west, east), SIGNS):
        assert pole.volume == pytest.approx((.12**2-2*.03**2)*(3.48+75*tan(pi/40)))
        for r in (2.97, 3.03):
            corner(pole.vertices, r*s, -.48, 0)
            for k in range(-5, 6, 2):
                # All six arrises of the lap on both flat cheeks.
                d = r/cos(pi/40)
                corner(pole.vertices, d*sin(k*pi/40), 3+d*cos(k*pi/40), 0)
    assert len(ties) == 4
    for belt, k, bias in zip(ties, (0, 0, -2, 2), (1, -1, 0, 0)):
        v = local(belt, k)
        x, _, z = v.T
        np.testing.assert_allclose(abs(x-bias*z), .024, atol=1e-9)
        for s, side, edge in product(SIGNS, repeat=3):
            # Seats, lift over the first turn, and return around the end flats.
            for q in (.024, .065, .09):
                rise = w if bias == -1 and q == .024 else 0
                for y in (.06+rise, .06+rise+w):
                    corner(v, side*bias*q+edge*.024, s*y, side*q)
            for q in (.12, .12+w):
                corner(v, side*bias*q+edge*.024, s*.03, side*q)


@pytest.mark.parametrize('w', [.009, .014, .020])
def test_crossing_lifts_on_both_faces(w):
    parts = [m for _, m in elm.bow(w)]
    fit_bow(parts, w)
    assert all(m.is_volume and m.body_count == 1 for m in parts)
    assert [m.euler_number for m in parts] == [2, 2, 0, 0, 0, 0]


def fit_sling(pole, rail, tie, side, k, h, station):
    p, r, t = [local(m, side*k, h, station+side*.06) for m in (pole, rail, tie)]
    assert len(t) == 40
    for s, edge in product(SIGNS, repeat=2):
        # The return touches the lower arris of the rail; it must not take
        # the chord diagonally through the rail on its way back up.
        for y in (-.18, -.06):
            corner(t, .08*s+.02*edge, y, .08*s)
            assert np.count_nonzero(np.linalg.norm(r[:, :2]-[s*.06, y], axis=1) < 1e-8) == 2
        for z, y in [(.06, -.03), (.06, .03), (.03, .06)]:
            corner(t, s*z+edge*.02, y, s*z)
            line = p[np.linalg.norm(p[:, 1:]-[y, s*z], axis=1) < 1e-8, 0]
            assert line.min() < -.1 and line.max() > .1


def test_angled_saddles_and_straight_walls():
    frame = list(elm.frame(1, False))
    rails = [m for role, m in frame if role == 'girt']
    ties = [m for role, m in frame if role == 'sling']
    assert len(rails) == 10 and len(ties) == 40
    for i, station in enumerate((-1.8, -.6, .6, 1.8)):
        for j, (s, (k, h)) in enumerate(product(SIGNS, elm.GIRTS)):
            pole = [m for role, m in frame if role == ('east' if s > 0 else 'west')][i]
            tie = ties[10*i+j]
            assert tie.is_volume and tie.euler_number == 0 and tie.body_count == 1
            fit_sling(pole, rails[j], tie, s, k, h, station)


def fit_scarf(parts):
    low, a, b, high = parts
    for s, t in product(SIGNS, repeat=2):
        x, y = .06*s, -.12+.06*t
        for rail in (low, high):
            corner(rail.vertices, x, y, 3*x)
        for band, z in [(a, -.12), (b, .12)]:
            for d in SIGNS:
                corner(band.vertices, x, y, z+.024*d)
    assert low.volume+high.volume == pytest.approx(.12**2 * 9.6)
    for band in (a, b):
        assert band.is_volume and band.euler_number == 0
        assert band.volume == pytest.approx(.048*(.144**2-.12**2))


def test_double_bound_girt():
    fit_scarf([m for _, m in elm.girt_run(2)])


@pytest.mark.parametrize('piece,axis', list(product(range(11), range(3))))
def test_translation_breaks_fit(piece, axis):
    shift = .009*np.eye(3)[axis]
    if piece < 6:
        parts = [m for _, m in elm.bow()]
        parts[piece].apply_translation(shift)
        with pytest.raises(AssertionError):
            fit_bow(parts, .014)
    elif piece < 10:
        parts = [m for _, m in elm.girt_run(2)]
        parts[piece-6].apply_translation(shift)
        with pytest.raises(AssertionError):
            fit_scarf(parts)
    else:
        frame = list(elm.frame(1, False))
        pole, rail, tie = [next(m for role, m in frame if role == r) for r in ('west', 'girt', 'sling')]
        tie.apply_translation(shift)
        with pytest.raises(AssertionError):
            fit_sling(pole, rail, tie, -1, 3, 0, -1.8)


def test_bark_rebates_conserve_stock_and_mitre():
    for k in (-9, 0, 9):
        sheets = list(elm.course(k, [-2.4, -1.14, .31, 1.44, 2.4]))
        assert all(m.is_volume and m.body_count == 1 for m in sheets)
        assert sum(m.volume for m in sheets) == pytest.approx(4.8*tan(pi/40)*(3.14**2-3.105**2))
        for a, b, z in zip(sheets, sheets[1:], [-1.14, .31, 1.44]):
            for x, dz in product(SIGNS, repeat=2):
                for m in (a, b):
                    corner(local(m, k), x*3.1225*tan(pi/40), .1225, z+dz*.05)


def test_aperture_not_just_the_centre_lines():
    tri = np.vstack([m.triangles for _, m in elm.longhouse(1)])
    clear = .92*2*3.105*tan(pi/40)
    # Slide an off-axis obstruction into the smoke opening: both diameters
    # still pass. Projected area must see even this 60 x 50 mm blockage.
    chip = elm.block(.10, .16, 5.8, 6, .27, .32)
    for faces, loss in [(tri, 0), (np.vstack([tri, chip.triangles]), .003)]:
        np.testing.assert_allclose(projection.rain_gaps(faces[:, :, [2, 1, 0]], [0, .5, 0], 4.8),
                                   [[-.46, .46]])
        np.testing.assert_allclose(projection.rain_gaps(faces, [0, .5, 0], 1.2),
                                   [[-clear/1.84, clear/1.84]])
        assert .96-projection.rain_sheltered_area(faces, [0, .5, 0], .8, 1.2) == pytest.approx(clear-loss)


def test_door_between_jambs():
    tri = np.vstack([m.triangles for _, m in elm.end(True)])
    np.testing.assert_allclose(projection.rain_gaps(tri[:, :, [0, 2, 1]], [0, -.1, 1.6], 6.28),
                               [[-.61, .61]])
    np.testing.assert_allclose(projection.rain_gaps(tri[:, :, [1, 2, 0]], [3, -.1, 0], 6),
                               [[0, 1.88]])


def test_village():
    assert builder('canandaigua_elm') is elm.members
    n = Counter(role for role, _ in elm.members())
    assert n['west'] == n['east'] == n['over'] == n['under'] == 148
    assert n['turn'] == 296 and n['sling'] == 1480 and n['splice'] == 620
    assert n['char'] == n['shutter'] == 34 and n['hoop'] == 136
    assert n['dryer'] == 68 and n['ledger'] == 272 and n['lintel'] == 12
    assert n['pale']+n['pole']+n['bark'] == 38*(15+16)
