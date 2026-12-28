from collections import Counter
import numpy as np
import pytest
from core.architecture import suido, timber_monuments


def fit(parts):
    assert all(m.is_volume for r,m in parts)
    assert Counter(r for r,m in parts)==dict(lock=1,lap=2,ear=2,shoe=1,heel=2)
    stock = dict(parts)
    key = stock['lock']
    faces = []
    for r,m in parts:
        if r not in ('lap','ear'):
            continue
        assert np.isclose(m.bounds[0,1],stock['shoe'].bounds[1,1])
        for z in m.bounds[:,2]:
            faces.append(z)
            assert key.bounds[0,2]<z<key.bounds[1,2]
            for x in key.bounds[:,0]:
                for y in key.bounds[:,1]:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-7
    assert np.allclose(sorted(faces),[-.6,-.32,-.32,0,0,.32,.32,.6])
    assert np.isclose(sum(m.volume for r,m in parts if r in ('lap','heel')),6*.64*.8-.16**2*.64)


def test_saddle():
    fit(list(suido.saddle()))


@pytest.mark.parametrize('fault',['missing','lock','lap','ear','shoe'])
def test_damage(fault):
    parts = list(suido.saddle())
    if fault=='missing':
        parts.pop()
    else:
        dict(parts)[fault].apply_translation([0,0,.4] if fault=='lock' else [0,.2,0])
    with pytest.raises(AssertionError):
        fit(parts)


def test_watershed():
    counts = Counter()
    levels = set()
    for role,m in timber_monuments.builder('suido')():
        counts[role] += 1
        if role=='water':
            levels.add(round(m.bounds[1,1],5))
    assert levels=={32.32}
    assert counts['mast']==counts['lock']==102 and counts['shore']==192
    assert counts['outlet']==8 and counts['tank']==2 and counts['board']==600
