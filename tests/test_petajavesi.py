from collections import Counter
import numpy as np
import pytest
from itertools import islice
from core.architecture.petajavesi import vault, seat, FOOT, ROOT
from core.architecture.timber_monuments import builder


def fit(parts):
    hip,left,right,bed,hood,key,counter,mast = parts
    def same(a,b):
        return np.allclose(a,b,atol=1e-9,rtol=0)
    if not (same(key.vertices[[2,3,6,7]],counter.vertices[[0,1,4,5]]) and
            same(bed.vertices[[0,1,4,5]],mast.vertices[[2,3,6,7]])):
        return False
    for fork,side in [(left,0),(right,1)]:
        ids = np.arange(4)+side*4
        if not same(fork.vertices[ids[:2]],bed.vertices[ids[2:]]):
            return False
        if not same(fork.vertices[ids[2:]],hood.vertices[ids[:2]]):
            return False
    for member,level in [(hip,0),(key,0),(counter,.36)]:
        v = member.vertices
        z = (v[:,0]+v[:,2])/ROOT
        x = (v[:,0]-v[:,2])/ROOT
        y = v[:,1]-24+(z+1.6)/ROOT
        if not (same(x.min()+x.max(),0) and same(z.min(),1.6 if member is hip else FOOT-.6)
                and same(y.max() if member is not key else y.min(),level)):
            return False
    return True


@pytest.mark.parametrize('i',range(8))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.045)
def test_shift(i,delta):
    parts = [m for r,m in islice(vault(),8)]
    assert fit(parts)
    parts[i].apply_translation(delta)
    assert not fit(parts)


def test_socket():
    stock = [m for _,m in seat()]
    assert all(m.is_volume for m in stock)
    assert sum(m.volume for m in stock)==pytest.approx(.9*12.5+1.2*(.6*1.36+1.5*.68+2*.36))
    strip = [m for r,m in vault() if r=='packer']
    for m in strip:
        x,y,z = m.vertices[[2,3,6,7]].T
        assert np.allclose(y+np.maximum(x,z),24)


def test_church():
    c = Counter(r for r,m in builder('petajavesi')())
    assert c['hip']==c['mast']==c['tusk']==4
    assert c['pine']==46*30*4 and c['rafter']==3200 and c['pew']==1440
