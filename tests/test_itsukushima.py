import numpy as np
import pytest
from core.architecture.itsukushima import block, members


@pytest.fixture(scope='module')
def stock():
    parts = {}
    for role,m in members():
        parts.setdefault(role,[]).append(m.bounds)
    return {role:np.array(boxes) for role,boxes in parts.items()}


def test_load_paths(stock):
    assert len(stock['pile']) == 154
    assert len(stock['deck']) == 1088
    for upper,lower,n in [('pile','bed',1), ('capbeam','pile',2), ('runner','capbeam',2),
                          ('deck','runner',4), ('beam','hashira',2), ('strut','beam',1),
                          ('purlin','strut',6), ('outrigger','plinth',1), ('post','plinth',1),
                          ('yoke','outrigger',1), ('brace','yoke',2), ('altar','dais',1)]:
        def supported(bearings):
            a,b = bearings.transpose(1,0,2)
            for lo,hi in stock[upper]:
                overlap = np.minimum(hi,b)-np.maximum(lo,a)
                if ((abs(lo[1]-b[:,1])<1e-6) & (overlap[:,::2]>.01).all(1)).sum()!=n:
                    return False
            return True
        base = stock[lower]
        if upper == 'purlin':
            base = np.concatenate([base,stock['porch']])
        assert supported(base), upper
        lo,hi = stock[upper][0]
        overlap = np.minimum(hi,base[:,1])-np.maximum(lo,base[:,0])
        index = np.flatnonzero((abs(lo[1]-base[:,1,1])<1e-6) & (overlap[:,::2]>.01).all(1))[0]
        assert not supported(np.delete(base,index,axis=0)), lower


def test_procession(stock):
    bounds = np.concatenate(list(stock.values()))
    def clear(boxes):
        a,b = boxes.transpose(1,0,2)
        for lo,hi in [([-1,0,-30],[1,2.5,2]), ([-52,0,-1],[52,2.5,1])]:
            if ((np.minimum(b,hi)-np.maximum(a,lo))>1e-6).all(1).any():
                return False
        return True
    assert clear(bounds)
    for x,z in [(0,-18),(0,-2),(38,0),(-26,0)]:
        assert not clear(np.vstack([bounds,[block(x,x+1,0,3,z,z+1).bounds]]))


def test_unbroken_surface(stock):
    def paved(deck):
        a,b = deck.transpose(1,0,2)
        for axis,start,end in [(2,-30,2),(0,-52,52)]:
            across = 2-axis
            spans = deck[(a[:,across]<=.1)&(b[:,across]>=.1),:,axis]
            for low,high in sorted(spans.tolist()):
                if low<=start+1e-7:
                    start = max(high,start)
            if start<end-1e-7:
                return False
        return True
    deck = stock['deck']
    assert paved(deck)
    for i in np.where((abs(deck.mean(1)[:,2])<.01)&(deck.mean(1)[:,0]>50))[0]:
        assert not paved(np.delete(deck,i,axis=0))
