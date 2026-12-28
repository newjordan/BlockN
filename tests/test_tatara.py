from collections import Counter
import numpy as np
from core.architecture.tatara import bent, block, forge, members


def test_monitor_bearings():
    stock = list(bent(3))
    def seated(parts):
        seats = Counter()
        for r,m in parts:
            if r!='jack':
                continue
            a,b = m.bounds
            side = int(np.sign(a[0]))
            high = m.vertices[m.vertices[:,1]>a[1]+1e-6]
            for k,n in parts:
                if k!='principal' or np.sign(n.centroid[0])!=side:
                    continue
                c,d = n.bounds
                if c[0]<=a[0] and b[0]<=d[0] and np.allclose(
                        high[:,1]+abs(high[:,0])/2,c[1]+max(abs(c[0]),abs(d[0]))/2):
                    seats[side,round(a[1])] += 1
        return seats=={(-1,8):3,(1,8):3,(-1,15):1,(1,15):1}
    assert seated(stock)
    stock.remove(next(p for p in stock if p[0]=='jack'))
    assert not seated(stock)


def test_bellows_travel_and_ports():
    def connected(parts):
        ducts = [m.bounds for r,m in parts if r=='duct']
        pipes = [m.bounds for r,m in parts if r=='tuyere']
        return len(pipes)==20 and all(any(abs(max(a[0],c[0])-min(b[0],d[0]))<1e-7
            and np.all(c[1:]<=a[1:]) and np.all(b[1:]<=d[1:]) for c,d in ducts) for a,b in pipes)
    for slope in (-.22,0,.22):
        stock = list(forge(slope))
        assert connected(stock)
        for r,m in stock:
            if r in ('hide','fulcrum'):
                v = m.vertices[m.vertices[:,1]>.18]
                assert len(v)==4 and np.allclose(v[:,1],.85+slope*np.sign(v[:,0])*v[:,2])
        stock.remove(next(p for p in stock if p[0]=='duct'))
        assert not connected(stock)


def test_smoke_slot_and_yards():
    parts = list(members())
    assert Counter(r for r,_ in parts)['coal']==5760
    def clear(stock):
        # The inclined cap rafters clear the slot on their soffit plane, not their AABB.
        for role,m in stock:
            if role=="taruki" and min(m.vertices[:,1]+abs(m.vertices[:,0])/2)>=15.5:
                continue
            if min(np.minimum(m.bounds[1],[1,15,2.4])-np.maximum(m.bounds[0],[-1,1.5,-2.4]))>0:
                return False
        return True
    assert clear(parts)
    assert not clear([('beam',block(-10,10,8,8.4,-.18,.18))])
