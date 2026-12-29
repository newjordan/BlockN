from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.banjar_intan import drawbore, profile
from core.architecture.timber_monuments import builder


def check(parts,d=0):
    tie,king,*pins = parts
    for c,pin in zip((-.33,.33),pins):
        for x,h in product((c-.08,c+.08),(11.52,11.72)):
            for m,y,zs in [(tie,h,(-.65,-.32,.32,.65)),(king,h+d,(-.32,.32)),(pin,h,(-.92,.92))]:
                for z in zs:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in drawbore()]
    parts[i].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        check(parts)


def test_draw():
    for loose in (False,True):
        parts = [m for _,m in drawbore(loose)]
        check(parts,.012*loose)
        assert all(m.is_volume and m.body_count==1 for m in parts)
        assert sum(m.volume for m in parts)==pytest.approx(
            17.2*1.3**2+1.6*1.3*15.7+.3*1.16*.64+2*.54*.16*.2)


def test_court():
    counts = Counter()
    for role,m in builder('banjar_intan')():
        counts[role]+=1
        if role=='rib' and abs(m.centroid[0])<12:
            x,y,z = m.vertices.T
            assert np.allclose(np.sort(profile(z)-y),[0]*4+[.4]*4)
    assert counts['king']==counts['tie']==55
    assert counts['pin']==counts['strut']==110
    assert counts['pile']==347 and counts['cushion']==180
