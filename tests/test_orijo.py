from collections import Counter
import numpy as np
import pytest
from core.architecture import orijo
from core.architecture.timber_monuments import builder


def fits(parts):
    bolster, bearing, heel, liner, shaft, washer, key = parts
    def face(m, axes=(0, 1)):
        return set(map(tuple, m.vertices[:, axes].round(7)))
    return (len(face(bolster) & face(bearing)) == 48 and
            len(face(heel) & face(liner)) == 48 and
            np.isclose(key.centroid[0], 0) and
            {p for p in face(shaft) if abs(p[1]) == .12} <= face(bearing) & face(liner) & face(washer) and
            face(key, (1, 2)) <= face(shaft, (1, 2)) and
            np.allclose([m.bounds[:, 2] for m in parts],
                        [[3.1,3.6],[3.1,3.6],[2.5,3],[2.5,3],[2.5,3.94],[3.6,3.72],[3.72,3.8]]))


@pytest.mark.parametrize('index', range(7))
def test_displaced_journal(index):
    parts = [m for _, m in orijo.journal()]
    assert fits(parts)
    parts[index].apply_translation([.02, .03, 0])
    assert not fits(parts)


@pytest.mark.parametrize('step', range(9))
def test_sweep(step):
    stock = list(orijo.leaf(step))
    for r, m in stock:
        assert m.bounds[0,0] >= -2 and m.bounds[1,0] <= 16
    planks = [m for r,m in stock if r == 'plank']
    assert len(planks) == 64
    angle = step*np.pi/24
    assert planks[-1].bounds[1,0] == pytest.approx(16*np.cos(angle)-.66*np.sin(angle))
    assert sum(r=='apronboard' for r,m in stock) == (step==0)
    box, bush = [next(m for r,m in stock if r==name and m.centroid[2]>0)
                 for name in ('bolster','bearing')]
    def points(m):
        return set(map(tuple, m.vertices.round(6)))
    assert len(points(box) & points(bush)) == 96


def test_ridges():
    c = Counter(r for r,m in builder('orijo')())
    assert c['shinbashira']==6 and c['gatepost']==16
    assert c['bolster']==c['cotter']==c['heel']==8
    assert c['diagonal']==64 and c['trunnion']==4 and c.total()>40000
