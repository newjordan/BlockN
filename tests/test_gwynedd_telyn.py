from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.gwynedd_telyn import cruck, BENTS, ridge
from core.architecture.timber_monuments import builder


def fit(parts,h,p):
    for i,(x,y) in enumerate(((-.44,h-1.15),(.44,h-.45))):
        peg = parts[i+2][1]
        np.testing.assert_allclose(peg.bounds,[[x-p,y-p,-.72],[x+p,y+p,.72]])
        for k,(_,blade) in enumerate(parts[:2]):
            for point in product((x-p,x+p),(y-p,y+p),((k-1)*.48,k*.48)):
                assert np.linalg.norm(blade.vertices-point,axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(cruck(24))
    parts[i][1].apply_translation(.035*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,24,.13)


@pytest.mark.parametrize('p',[.08,.13,.2])
def test_lap(p):
    for z in BENTS:
        h = ridge(z)-3
        parts = list(cruck(h,p))
        fit(parts,h,p)
        assert all(m.is_volume and m.body_count==1 for _,m in parts)
        assert sum(m.volume for _,m in parts)==pytest.approx(32*1.6*.96+8*p*p*.48)
        for s,(_,m) in zip((-1,1),parts):
            assert np.linalg.norm(m.vertices-[s*16,.5,0],axis=1).min()<1e-8


def test_hall():
    c = Counter(r for r,m in builder('gwynedd_telyn')())
    assert c['blade']==c['peg']==c['ishi']==38
    assert c['string']==144 and c['seat']==76 and c['rafter']==1440
