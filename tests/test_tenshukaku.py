from collections import defaultdict

import numpy as np
import pytest

from core.architecture.tenshukaku import members


@pytest.fixture(scope='module')
def keep():
    stock = defaultdict(list)
    for role, m in members():
        stock[role].append(m)
    return stock


def test_batter_and_bond(keep):
    corners = sorted(keep['sangi'], key=lambda m: m.bounds[0, 1])
    assert len(corners) == 48
    widths = []
    for i in range(12):
        for m in corners[i*4:i*4+4]:
            assert m.extents[2*(i%2)] > 2.79 > m.extents[2*(1-i%2)]
        widths.append(max(m.bounds[1, 0] for m in corners[i*4:i*4+4]))
    assert np.all(np.diff(widths)<0) and np.all(np.diff(widths, 2)>0)
    assert len(keep['shinbashira']) == 2
    for mast in keep['shinbashira']:
        assert np.allclose(mast.bounds[:, 1], [3, 26.52])
        assert not intersects(mast.bounds, [m.bounds for m in keep['board']])


def intersects(box, stock):
    lo, hi = np.array(stock).transpose(1, 0, 2)
    return ((np.minimum(hi, box[1])-np.maximum(lo, box[0]))>1e-6).all(1).any()


def locked(post, tie, keys):
    if post.euler_number != 0:
        return False
    hole = post.vertices[8:]
    lo, hi = hole.min(0), hole.max(0)
    packed = tie.vertices[(tie.vertices[:, 0]>=lo[0]-1e-6) & (tie.vertices[:, 0]<=hi[0]+1e-6)
                          & (abs(tie.vertices[:, 2]-lo[2]-.1)<.101)]
    return (len(packed) == 8 and np.allclose(packed.min(0), lo) and
            np.allclose(packed.max(0), hi-[0, .1, 0]) and
            np.isclose(sum(k.volume for k in keys if np.all(k.bounds[0]>=lo-1e-6)
                           and np.all(k.bounds[1]<=hi+1e-6)), .008))


def test_mortises_and_missing_wedge(keep):
    assert len(keep['hashira']) == 40
    for i, post in enumerate(keep['hashira']):
        keys = keep['kusabi'][2*i:2*i+2]
        tie = keep['nuki'][i//2]
        assert locked(post, tie, keys)
        assert not locked(post, tie, keys[1:])


def clear_flights(steps, obstacles):
    if len(steps) != 100:
        return False
    boxes = np.array(obstacles)
    for i, step in enumerate(steps):
        x, y, z = step.bounds.mean(0)
        if not np.allclose([x, y+.05, z], [.8*(-1)**(i//20), 3.2+.2*i,
                                            (.24*(i%20)-2.28)*(-1)**(i//20)]):
            return False
        if intersects([[x-.51, y+.05, z-.11], [x+.51, y+2.05, z+.11]], boxes):
            return False
    return True


def test_stairs_and_blocked_well(keep):
    boxes = [m.bounds for role, items in keep.items() if role not in ('tread', 'string') for m in items]
    assert clear_flights(keep['tread'], boxes)
    assert not clear_flights(keep['tread'], boxes+[[[-2, 10.8, -2], [2, 11, 2]]])
    for s in (-1, 1):
        x = 5.6*s
        assert not intersects([[x-.65, 6, -11], [x+.65, 9.6, -10.35]], boxes)


def seated(beam, supports):
    foot, head = beam.bounds
    for support in supports:
        lo, hi = support.bounds
        overlap = np.minimum(hi, head)-np.maximum(lo, foot)
        if np.isclose(hi[1], foot[1]) and min(overlap[0], overlap[2]) > .09:
            yield support


def test_load_paths_and_lost_strut(keep):
    for beam in keep['joist'] + keep['trimmer']:
        assert len(list(seated(beam, keep['sleeper'] + keep['keta']))) == 4
    crown, ridge = keep['crown'][0], keep['munagi'][0]
    assert len(list(seated(crown, keep['shinbashira']))) == 2
    assert all(list(seated(post, [crown])) for post in keep['tsuka'])
    assert len(list(seated(ridge, keep['tsuka']))) == 2
    assert len(list(seated(ridge, keep['tsuka'][1:]))) < 2
