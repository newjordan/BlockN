import numpy as np
from core.architecture import tsurugaoka as t
from core.architecture.timber_monuments import builder


def test_reciprocal_laps():
    beams = list(t.lattice())
    def fit():
        def shoulders(role):
            return sorted(tuple(p.round(6)) for r,m in beams if r==role
                          for p in m.vertices if np.isclose(p[1],1.3))
        a,b = shoulders('summer'),shoulders('cross')
        return len(a)==100 and a==b
    assert fit()
    beams[-1][1].apply_translation([0,0,.1])
    assert not fit()
    beams.pop()
    assert not fit()


def test_four_valleys():
    parts = list(t.roofs())
    def seam(role):
        v = np.vstack([m.vertices for r,m in parts if r==role])
        x,y,z = v.T
        mask = np.isclose(np.minimum(z,26-z),4+abs(x)*2/3) & (abs(x)<=6)
        return set(map(tuple,v[mask].round(5)))
    edge = seam('kawara')
    assert len(edge)==49*2*2 and edge==seam('valley')
    next(m for r,m in parts if r=='valley').apply_translation([0,.2,0])
    assert edge!=seam('valley')


def test_procession():
    parts = [(r,m.bounds.copy()) for r,m in builder('tsurugaoka')()]
    stairs = [b for r,b in parts if r=='tread']
    def clear():
        return (len(stairs)==80 and all(np.allclose(b[1],[6,(i+1)/5,-40+(i+1)*.375])
                for i,b in enumerate(stairs)) and not any(np.all(b[0]<[1,19,28]) and
                np.all(b[1]>[-1,16.001,-10]) for _,b in parts))
    assert clear()
    stairs[31][1,1] += .2
    assert not clear()
    stairs[31][1,1] -= .2
    assert clear()
    parts.append(('fallen',np.array([[-3,16,8],[3,17,9]])))
    assert not clear()
