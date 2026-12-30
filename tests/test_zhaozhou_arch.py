"""Fast world-mesh survey. The plate command repeats the flow and rib audits on GLB."""
from collections import Counter
from math import pi, sin

import numpy as np
import pytest

from core.architecture.stone_routes import blocked
from core.architecture.zhaozhou_arch import (
    ANGLE, BACK, END, EYES, PAVING, RADIUS, RISE, SPAN, SPRING, STONES,
    Bridge, aperture_areas, arc, crossings, deck, eye_arc, fan_faults, route, waterways,
)


@pytest.fixture(scope='module')
def stones():
    records = []
    Bridge(lambda role, mesh, **p: records.append((role, mesh.triangles, p))).assemble()
    return records


@pytest.fixture(scope='module')
def tri(stones):
    return np.concatenate([t for _, t, _ in stones])


def test_rib_masonry_and_skew_springs(stones, tri):
    assert 8000 < len(stones) < 10000
    a, b, c = tri.transpose(1, 0, 2)
    starts = np.cumsum([0] + [len(t) for _, t, _ in stones[:-1]])
    volumes = np.add.reduceat(np.einsum('ij,ij->i', a, np.cross(b, c))/6, starts)
    assert np.min(volumes) > .00008
    ribs = [(t, p) for r, t, p in stones if r == 'rib']
    assert Counter(p['strip'] for _, p in ribs) == dict.fromkeys(range(28), 60)
    # All 28 strips terminate on the same inclined bed at both ends.
    for side in (-1, 1):
        ends = [t.reshape(-1, 3) for t, p in ribs if p['bank'] == side and p['stone'] == STONES-1]
        # Socket grids subdivide the foot internally. Measure each stone's two arrises.
        toes = []
        for v in ends:
            foot = v[abs(v[:, 1]-SPRING) < 1e-6]
            assert np.allclose(foot[:, 0]*side, 37.37/2)
            assert abs(v[:, 0]).max() == pytest.approx(SPAN/2+1.02*sin(ANGLE))
            toes.append((foot[:, 2].min(), foot[:, 2].max()))
        bounds = np.linspace(-1, 1, 29)*(4.25+.25*SPAN/50.9)
        assert np.allclose(sorted(toes), np.column_stack((bounds[:-1], bounds[1:])))
    assert np.ptp(tri[:, :, 0]) == pytest.approx(50.9)


def test_dovetails_bite_both_ribs(stones):
    main = [(r,t,p) for r,t,p in stones if r in ('rib', 'key')]
    keys = [t for r,t,p in main if r == 'key']
    assert len(keys) == 216
    assert not list(fan_faults(np.concatenate([t for _,t,_ in main])))
    # A missing iron must expose a socket, not reveal an unbroken decorative soffit.
    for role, shift in (('key', None), ('key', [.018,0,0]), ('rib', [0,0,.012])):
        damaged = []
        for r, t, p in main:
            if r == role and p['bank'] == -1 and p['stone'] == 9 and p.get('strip', p.get('joint')) == 7:
                if shift is None:
                    continue
                t = t+shift
            damaged.append(t)
        assert {row[:2] for row in fan_faults(np.concatenate(damaged))} == {(-1,9)}


def intact(triangles, x, z):
    """Follow a plumb line from the lowest intrados or footing to a paved lane."""
    t = triangles[(triangles[:, :, 0].min(1) < x) & (triangles[:, :, 0].max(1) > x)]
    h = crossings(t[:, :, [0, 2, 1]], x, z)
    if not len(h) or len(h)%2:
        return False
    # Below spring the stepped toe projects into the river. Ignore just that spur.
    x = abs(x)
    h = h[h >= SPRING-1e-6] if x < SPAN/2 else h
    soffit = np.interp(x, *zip(*(arc(i) for i in range(STONES+1)))) if x < SPAN/2 else 0
    profile = [soffit]
    for eye in EYES:
        if abs(x-eye[0]) < eye[2]:
            sill = [arc(i, BACK) for i in range(STONES+1)]
            profile.extend([np.interp(x, *zip(*sill)), np.interp(x, *zip(*eye_arc(eye)))])
    profile.append(deck(x)+PAVING)
    if len(h) < 2 or len(h)%2:
        return False
    # Both crossings at a bed must coincide. Keep both edges of a real void.
    exposed = h[np.r_[True, np.repeat(np.abs(h[2::2]-h[1:-1:2]) > 3e-6, 2), True]]
    return len(exposed) == len(profile) and np.allclose(exposed, profile, atol=3e-6, rtol=0)


def test_skewback_to_wearing_surface_and_lost_seat(stones, tri):
    for x in np.arange(-END+.041, END, .363):
        assert intact(tri, x, 1.279), x
    x, z = 18.917, 2.106
    assert intact(tri, x, z)
    # Remove only one of the springer's inclined stones, leaving the face elevations intact.
    lost = next(t for r,t,p in stones if r == 'skewback' and t[:,:,0].min() < x < t[:,:,0].max()
                and t[:,:,2].min() < z < t[:,:,2].max() and p['course'] == 0)
    assert not intact(np.concatenate([t for _,t,_ in stones if t is not lost]), x, z)


def test_five_lights_and_buried_obstruction(stones, tri):
    # Areas of circular segments with the model's chordal (not smooth) soffits.
    main = STONES*RADIUS**2*sin(ANGLE/STONES)-SPAN/2*(RADIUS-RISE)
    sill = np.array([arc(i, BACK) for i in range(STONES+1)])
    small = []
    for x, s, r, _, n in EYES:
        xs = np.linspace(x-r, x+r, 2001)
        h = SPRING+s-np.interp(xs, *sill.T)
        small.append(sum(h[1:]+h[:-1])*r/2000+n/2*r*r*sin(pi/n))
    assert aperture_areas(tri) == pytest.approx([*small[::-1],main,*small], abs=2e-5)
    level = SPRING+5.76
    gaps = next(waterways(tri, [level]))
    assert len(gaps) == 5
    block = next(t for r,t,p in stones if r == 'spandrel')
    fallen = block-block.mean((0,1))+[15.15, level, -.81]
    assert abs(fallen[:,:,2]).max() < 2
    damaged = next(waterways(np.concatenate([tri,fallen]), [level]))
    assert len(damaged) == 6 and damaged[3,1] < 15.15 < damaged[4,0]


def test_all_three_lanes_and_missing_paver(stones, tri):
    assert not list(blocked(tri, route()))
    track = next(t for r,t,p in stones if r == 'track' and p['bank'] == 1)
    x, _, z = track.mean((0,1))
    rest = np.concatenate([t for _,t,_ in stones if t is not track])
    point = [(x, z, deck(x)+PAVING)]
    assert list(blocked(rest, point))
    assert list(blocked(np.concatenate([tri, track+[0,.55,0]]), point))
