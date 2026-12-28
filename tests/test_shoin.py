import numpy as np
from core.architecture.shoin import floor, partition, members, block


def stock(parts):
    out = {}
    for role,m in parts:
        out.setdefault(role,[]).append(m.bounds)
    return {k:np.array(v) for k,v in out.items()}


def test_singing_floor():
    p = stock(floor())
    def gripped(lips):
        for a,b in p['nail']:
            contact = lips[(lips[:,0,2]<a[2]) & (lips[:,1,2]>b[2]) &
                           (lips[:,0,1]>a[1]) & (lips[:,1,1]<b[1])]
            if not (np.isclose(contact[:,1,0],a[0]).any() and np.isclose(contact[:,0,0],b[0]).any()):
                return False
        return True
    assert len(p['nail'])==192 and gripped(p['lip']) and not gripped(p['lip'][1:])


def test_bypass():
    for t in np.linspace(0,1,9):
        p = stock(partition(10,t))
        leaves = p['leaf']
        for a,b in leaves:
            assert ((np.minimum(b,leaves[:,1])-np.maximum(a,leaves[:,0])>1e-7).all(1)).sum()==1
        assert np.isclose(leaves[10,0,0]-leaves[9,1,0],2*t)


def test_palace_links():
    p = stock(members())
    assert len(p['tatami'])==240
    for x,z in ((6,8),(18,36)):
        def connected(deck):
            spans = deck[(deck[:,0,0]<x)&(deck[:,1,0]>x)&(deck[:,0,2]>=z)&(deck[:,1,2]<=z+12)]
            spans = spans[spans[:,0,2].argsort()]
            return np.allclose(spans[:,1,1],.9) and np.allclose(np.r_[z,spans[:,1,2]],np.r_[spans[:,0,2],z+12])
        assert connected(p['walk']) and not connected(p['walk'][p['walk'][:,0,2]!=z+6])
        def clear(stock):
            return not any((np.minimum(b,[x+1,3,z+12])-np.maximum(a,[x-1,.9,z])>1e-6).all() for a,b in stock)
        assert clear(np.concatenate(list(p.values())))
        assert not clear([block(x,x+1,1,3,z,z+1).bounds])
    def seated(plates):
        for a,b in p['packing']:
            if not any(np.isclose(d[1],a[1]) and c[0]<=a[0]<b[0]<=d[0] and
                       c[2]<=a[2]<b[2]<=d[2] for c,d in plates):
                return False
        return True
    assert len(p['packing'])==192 and seated(p['keta']) and not seated(p['keta'][1:])
