from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.pinisi import partners, sail
from core.architecture.timber_monuments import builder


def seated(parts):
    vertices = [set(map(tuple,m.vertices.round(6))) for m in parts]
    for n,h in enumerate((12,20)):
        for i,x in enumerate((-.25,.25)):
            for a,b,s in product((-1,1),repeat=3):
                p = (round(x+a*.06,6),round(h+.4+b*.06,6))
                fork = vertices[4*n+1+int(s>0)]
                if not all((*p,z*s) in stock for z,stock in [(.25,vertices[0]),(.25,fork),(.55,fork),(.78,vertices[4*n+3+i])]):
                    return False
    return True


@pytest.mark.parametrize('part',range(9))
@pytest.mark.parametrize('delta',.02*np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,delta):
    parts = [m for _,m in partners(66)]
    assert seated(parts)
    parts[part].apply_translation(delta)
    assert not seated(parts)


def test_rebates():
    parts = [m for _,m in partners(66)]
    assert all(m.is_volume for m in parts)
    assert np.isclose(sum(m.volume for m in parts),62-2*.5*.8+4*14*.3*.8+4*.12**2*.46)


@pytest.mark.parametrize('s',[-1,1])
def test_seams(s):
    panels = [set(map(tuple,m.vertices)) for _,m in sail(s,45)]
    for i,j in product(range(24),range(40)):
        k = i*40+j
        if i: assert len(panels[k]&panels[k-40])==4
        if j: assert len(panels[k]&panels[k-1])==4


def test_palace():
    c = Counter(r for r,m in builder('pinisi')())
    assert (c['mast'],c['fork'],c['peg'],c['pile'],c['kawara'])==(7,28,28,1372,70560)
