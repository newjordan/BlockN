from collections import Counter
import numpy as np
import pytest
from core.architecture.podhale_zima import saddle, shingles, roof_height
from core.architecture.timber_monuments import builder


def fit(parts,hand):
    beam,shoe,key = [m for _,m in parts]
    for x in (-.18,.18):
        for s in (-1,1):
            for m in (beam,shoe):
                for y in (0,1):
                    p = [x,y,s*.26+hand*.42*x]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
            for y in (1,1.25+.14*x):
                p = [x,y,s*.12+hand*.42*x]
                assert np.linalg.norm(shoe.vertices-p,axis=1).min()<1e-8
            for u in (-.78,.78):
                for y in (1,1.25+.14*u):
                    p = [u,y,s*.12+hand*.42*u]
                    assert np.linalg.norm(key.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('hand',[-1,1])
@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(hand,index,axis):
    parts = list(saddle(hand))
    fit(parts,hand)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(4+1.2*.6*.78+.36*.55*.52+1.2*.25*.24)
    parts[index][1].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,hand)


def test_valley_creases():
    for i,(_,m) in enumerate(shingles()):
        r,c = divmod(i,80)
        if r in (c,79-c):
            for x,y,z in m.triangles_center:
                assert -1e-8<=y-roof_height(x,z)<=.19000001


def test_palace():
    c = Counter(r for r,_ in builder('podhale_zima')())
    assert c['ridge']==c['shoe']==c['key']==c['king']==72
    assert c['spire']==10 and c['valley']==24 and c['rafter']==144
    assert c['snow']+c['ice']+c['slate']==38400
