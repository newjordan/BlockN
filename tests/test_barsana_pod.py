from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.barsana_pod import members, panel, level, RIBS


def check(parts,x,z):
    # Undo the secant shear; check both bore exits and each pin independently.
    a,b = level(x-2),level(x+2)
    for i,(_,m) in enumerate(parts[:4]):
        u,v,w = (m.vertices-[x,(a+b)/2,z]).T
        v = v-u*(b-a)/4
        points = np.round(np.column_stack(((v+u)/2,(v-u)/2,w)),7)
        ends = [(-.3,0),(0,.3),(-.42,.42),(-.42,.42)][i]
        for sign in (-1,1):
            if i>=2 and sign!=2*i-5:
                continue
            edge = [.05*sign,.13*sign]
            for p in product(edge,edge,ends):
                assert np.any(np.all(np.isclose(points,p),axis=1))


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_shift(i,axis):
    parts = list(panel(-46,1.5))
    parts[i][1].apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        check(parts,-46,1.5)


def test_arch():
    for z in RIBS:
        last = None
        for x in range(-46,48,4):
            parts = list(panel(x,z))
            check(parts,x,z)
            assert all(m.is_volume for _,m in parts)
            assert sum(m.volume for _,m in parts[:4])==pytest.approx(
                2*4*.76*.6-2*.38**2*.6+4*.08**2*.24)
            def plane(c):
                return sorted(tuple(p.round(7)) for _,m in parts[4:] for p in m.vertices if p[0]==c)
            if last is not None:
                assert len(last)==8 and plane(x-2)==last
            last = plane(x+2)


def test_crossing():
    counts = Counter(r for r,_ in members())
    assert counts['pin']==192 and counts['chord']==192 and counts['spandrel']==100
    assert counts['hip']==40 and counts['mast']==8 and counts['slate']==18684
