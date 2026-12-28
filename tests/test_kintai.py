import numpy as np
import pytest
from core.architecture.kintai import members, RIBS


@pytest.fixture(scope='module')
def stock():
    parts = {}
    for role,mesh in members():
        parts.setdefault(role,[]).append(mesh)
    return parts


def test_rib_chains(stock):
    # Unroll each leaf against the actual walking surface. Check all vertices,
    # not bounding boxes (a sloping board spans several courses in height).
    surface = {}
    for plank in stock['deck']:
        for x,y,z in plank.vertices:
            surface[x] = max(surface.get(x,-10),y)
    def chains(beams):
        rows = {(z,j): [] for z in RIBS for j in range(4)}
        for beam in beams:
            x,y,z = beam.vertices.T
            depth = y-np.array([surface[u] for u in x])+1.5
            j = round(depth.min()/.22)
            if not np.allclose(depth.reshape(-1,4),.22*np.array([j,j+1,j+1,j])):
                return False
            rows[round(z.mean()),j].append((x.min(),x.max()))
        for z,j in rows:
            end = -90
            for a,b in sorted(rows[z,j]):
                if a!=end:
                    return False
                end = b
            if end!=90:
                return False
            if j:
                seams = {a for a,b in rows[z,j-1]} & {a for a,b in rows[z,j]}
                if seams!=set(range(-90,90,36)):
                    return False
        return True
    ribs = stock['leaf']+stock['lamina']
    assert chains(ribs)
    assert not chains(ribs[:107]+ribs[108:])


def test_springings(stock):
    tables = np.array([m.bounds for m in stock['table']])
    def seated(corbels, bases):
        for x in range(-72,73,36):
            for z in RIBS:
                for sign in (-1,1):
                    u = x+sign*17.25
                    if not any(a[0]<u<b[0] and a[2]<z<b[2] and abs(b[1]+2.22)<1e-7
                               for a,b in bases):
                        return False
                    layers = sorted((a[1],top,b[0]-a[0]) for (a,b),top in corbels
                                    if a[0]<u<b[0] and a[2]<z<b[2])
                    if len(layers)!=3 or not np.allclose(layers,[(-2.22,-1.98,1.5),
                            (-1.98,-1.74,3),(-1.74,-1.5,4.5)]):
                        return False
        return True
    arms = [(m.bounds,m.vertices[:,1].reshape(-1,4)[0 if abs(m.vertices[0,0])%36==18 else -1].max()) for m in stock['corbel']]
    assert seated(arms,tables)
    assert not seated(arms[1:],tables)
    assert not seated(arms,tables[1:])


def test_walk(stock):
    def continuous(deck):
        end,level = -90,0
        for plank in deck:
            x,y,z = plank.vertices.T
            if x.min()!=end or z.min()>-2 or z.max()<2 or abs(y[x==end].max()-level)>1e-7:
                return False
            end = x.max()
            level = y[x==end].max()
        return end==90 and abs(level)<1e-7
    deck = stock['deck']
    assert len(deck)==720 and continuous(deck)
    assert not continuous(deck[:360]+deck[361:])
