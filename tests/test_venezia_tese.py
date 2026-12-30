from collections import Counter, defaultdict
from itertools import product

import numpy as np
import pytest

from core.architecture import venezia_tese as yard
from core.architecture.timber_monuments import builder


def corner(mesh, x, y, z):
    assert np.linalg.norm(mesh.vertices - [x, y, z], axis=1).min() < 1e-8


def cradle_fit(parts, flare):
    bed, port, starboard, drift = parts
    for s, jaw in [(-1, port), (1, starboard)]:
        for t, u in product((-1, 1), repeat=2):
            for y in (.16, .26, .40, .50):
                x = s * (.82 + t * (.26 - flare * (y-.16)/.34))
                for m in (bed, jaw):
                    corner(m, x, y, u*.45)
                    if y in (.26, .40):
                        corner(m, x, y, u*.08*(1 + .15*x))
            for y in (.26, .40):
                corner(drift, s*2.4, y, u*.08*(1 + .15*s*2.4))


@pytest.mark.parametrize('flare', [.05, .10, .15])
def test_taper_through_both_dovetails(flare):
    parts = [m for _, m in yard.cradle(flare)]
    cradle_fit(parts, flare)
    assert all(m.is_volume and m.body_count == 1 for m in parts)
    assert [m.euler_number for m in parts] == [-4, 0, 0, 2]
    # Uncut bed, two sloping cheek tops and only the exposed ends of the drift.
    assert sum(m.volume for m in parts) == pytest.approx(.90*(4*.50 + 2*1.12*.32) + .8*.14*.16)


def truss_fit(parts, w):
    tie, king, strap, bolt, cotter, *arms = parts
    assert king.bounds[0, 1] - tie.bounds[1, 1] == pytest.approx(.16)
    assert strap.bounds[0, 1] + .08 == pytest.approx(tie.bounds[0, 1])
    for s, t, u in product((-1, 1), repeat=3):
        x, y = s*w, 10.76 + t*w
        for m, z in [(king, .28), (strap, .28), (strap, .36), (bolt, .36)]:
            corner(m, x, y, u*z)
        for m, d in [(bolt, x), (cotter, s*.31)]:
            lip = 10.72 if t < 0 else 10.80 - .08*d
            corner(m, d, lip, .41 + .05*u)
    for s, blade, brace in zip((-1, 1), arms[::2], arms[1::2]):
        for z in (-.21, .21):
            for x, y in [(6.85, 10), (6.85, 9.88), (7.28, 9.88),
                         (7.28, 9.74), (7.66, 9.74), (7.66, 10)]:
                corner(blade, s*x, y, z)
                corner(tie, s*x, y, z)
            # Square abutment of the principal against the flared head.
            head = abs(king.vertices[:, 0]).max()
            assert head - .34 == pytest.approx(.6*(14.74 - .6*head - 13.906))
            for x, y in [(.34, 13.906), (head, 14.74 - .6*head)]:
                corner(king, s*x, y, np.sign(z)*.28)
                corner(blade, s*x, y, z)
        for x, y, z in product((.22, .34), (10.54, 11.12), (-.16, .16)):
            corner(king, s*x, y, z)
            corner(brace, s*x, y, z)
        tips = brace.vertices[abs(brace.vertices[:, 0]) > 1]
        assert len(tips) == 4
        for x, y, z in tips:
            assert y + .6*abs(x) == pytest.approx(14.11)
            assert abs(z) < .21


@pytest.mark.parametrize('w', [.08, .10, .13])
def test_suspended_tie(w):
    parts = [m for _, m in yard.truss(w)]
    truss_fit(parts, w)
    assert all(m.is_volume and m.body_count == 1 for m in parts)
    assert [m.euler_number for m in parts] == [2, 0, -2, 0, 2, 2, 2, 2, 2]
    assert parts[2].volume == pytest.approx(.44*.08*.72 + .16*(.44*1.62 - 4*w*w))
    assert parts[3].volume == pytest.approx(.1*.32**2 + .96*4*w*w - .10*.08*2*w)


@pytest.mark.parametrize('index,axis', list(product(range(13), range(3))))
def test_shift_breaks_fit(index, axis):
    if index < 4:
        stock, check = yard.cradle(), cradle_fit
    else:
        stock, check = yard.truss(), truss_fit
        index -= 4
    parts = [m for _, m in stock]
    parts[index].apply_translation(.024*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(parts, .10)


def facets(mesh, reverse=False):
    """Canonical cyclic order: different diagonals or winding must not match."""
    tris = mesh.triangles.round(8)
    if reverse:
        tris = tris[:, ::-1]
    return {min((a, b, c), (b, c, a), (c, a, b)) for a, b, c in
            (map(tuple, t) for t in tris.tolist())}


def test_every_rib_on_the_launch_grade():
    ship = defaultdict(list)
    for role, mesh in yard.slip(10):
        ship[role].append(mesh)
    keel, keelson = ship['keel'][0], ship['keelson'][0]
    assert keel.euler_number == keelson.euler_number == 2 - 2*44
    assert keel.volume == pytest.approx(.62*(.56*44 - .1**2*44))
    skin = set()
    for role in ('garboard', 'strake', 'wale', 'gunwale'):
        for m in ship[role]:
            skin.update(facets(m, reverse=True))
    for j in range(44):
        floor, pin = ship['floor'][j], ship['trenail'][j]
        assert floor.euler_number == 0
        for s, t in product((-1, 1), repeat=2):
            z = j - 21.5 + t*.05
            rise = 1.22 + z/24
            top = 1.41 + .155*(z/22)**4
            for mesh, lo, hi in [(keel, .50, 1.12), (floor, 1.12, top),
                                 (keelson, top, top+.22), (pin, .50, top+.25)]:
                for y in (lo, hi):
                    corner(mesh, s*.05, rise+y, z)
        # Three longitudinal cells per contact and two triangles per cell.
        assert len(facets(floor) & skin) == 2*2*3*2
        lap = facets(floor, reverse=True)
        for side in range(2):
            arm = facets(ship['futtock'][2*j + side])
            assert len(arm & lap) == 4*3*2  # two courses and two shoulders
            assert len(arm & skin) == 8*3*2


def test_three_tese():
    assert builder('venezia_tese') is yard.members
    counts = Counter(role for role, m in yard.members())
    assert counts['monaco'] == counts['stirrup'] == counts['cotter'] == counts['tie'] == 51
    assert counts['principal'] == counts['strut'] == 102
    assert counts['drift'] == counts['bed'] == counts['port'] == counts['starboard'] == 45
    assert counts['trenail'] == counts['floor'] == 132 and counts['futtock'] == 264
    assert counts['keel'] == counts['keelson'] == 3
    assert counts['bank'] == 32 and counts['garboard'] == 44 and counts['strake'] == 242
