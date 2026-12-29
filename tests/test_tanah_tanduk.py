from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tanah_tanduk import scissors, profile
from core.architecture.timber_monuments import builder


def fit(parts,b,h,k):
    for u,v in product([-k,k],repeat=2):
        y,z = h/2+(v-u)*h/(4*b),(u+v)/2
        for mesh,ends in zip(parts,[(-.4,0),(0,.4),(-.85,.85)]):
            for x in ends:
                assert np.linalg.norm(mesh.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('k',[.09,.13,.2])
def test_half_laps(k):
    for x in range(0,33,4):
        b,r = profile(x)
        h = r-.4
        parts = [m for _,m in scissors(b,h,k)]
        fit(parts,b,h,k)
        assert all(m.is_volume and m.body_count==1 for m in parts)
        assert [m.euler_number for m in parts]==[0,0,2]
        assert sum(m.volume for m in parts)==pytest.approx(1.28*h+(.9*(2*k)**2-.8**3)*h/(4*b))


@pytest.mark.parametrize('i,d',list(product(range(3),repeat=2)))
def test_damage(i,d):
    parts = [m for _,m in scissors(2,10)]
    parts[i].apply_translation(.1*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,2,10,.13)


def test_bearings():
    counts = Counter()
    seats = set()
    for role,m in builder('tanah_tanduk')():
        counts[role] += 1
        if role=='ridge':
            seats.update(tuple(p.round(6)) for p in m.vertices)
        if role in ('meranti','surian'):
            assert m.bounds[0,1]==pytest.approx(14)
            for x,y,z in m.vertices:
                if np.isclose(y,m.bounds[1,1]) and np.isclose(abs(abs(z)-profile(round(x))[0]),.4):
                    for dx in (-.5,.5):
                        assert (round(x)+dx,round(y,6),round(z,6)) in seats
    assert counts['meranti']==counts['surian']==counts['tusk']==17
    assert counts['ridge']==288
    assert counts['ink']==2232 and counts['charcoal']==2232+4*5*36
