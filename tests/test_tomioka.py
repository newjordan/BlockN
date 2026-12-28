import numpy as np
from core.architecture.tomioka import block, members, frame, station


def test_truss_seats():
    parts = list(frame(0))
    def fitted(stock):
        for s in (-1,1):
            for role in ('queen','strut','heel'):
                seats = [m for r,m in stock if r==role and m.centroid[0]*s>0]
                if len(seats)!=1:
                    return False
                v = seats[0].vertices
                high = v[:,1]>6.401
                if high.sum()!=4 or not np.allclose(v[~high,1],6.4):
                    return False
                if not np.allclose(v[high,1]+abs(v[high,0])/2,10.4):
                    return False
        return True
    assert fitted(parts)
    for role in ('queen','heel','strut'):
        assert not fitted([p for p in parts if p[0]!=role])


def test_drive_contacts():
    parts = list(station(3,2))
    def engaged(stock):
        for r,m in stock:
            if r=='pulley':
                a,b = m.bounds
                for x in (a[0],b[0]):
                    if not any(k=='belt' and np.isclose(n.bounds[:,0],x).any()
                               and np.isclose(n.bounds[:,1],m.centroid[1]).any()
                               and a[2]<n.centroid[2]<b[2] for k,n in stock):
                        return False
        return True
    assert engaged(parts)
    assert not engaged(parts[:-1])


def test_wagon_route():
    stock = list(members())
    assert sum(r=='tie' for r,_ in stock)==25
    assert sum(r=='spindle' for r,_ in stock)==144
    def clear(parts):
        return all(min(np.minimum(b,[1.95,4,49])-np.maximum(a,[-1.95,0,-49]))<=0
                   for _,m in parts for a,b in [m.bounds])
    assert clear(stock)
    assert not clear(stock+[('crate',block(-1,1,0,1,12,13))])
