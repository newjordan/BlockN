import numpy as np
from core.architecture.kofuku import hip, block
from core.architecture.timber_monuments import builder


def test_hip_key():
    parts = list(hip())
    def fitted():
        keys = [m for r,m in parts if r=='peg']
        if len(keys)!=1:
            return False
        key = keys[0]
        for r,m in parts:
            if r in ('upper','lower'):
                # Compare edges in unrolled sector coordinates.
                def corners(p):
                    x,_,z = p.vertices.T
                    return np.column_stack((-z,-x/z))
                lo,hi = corners(m).min(0),corners(m).max(0)
                pin = corners(key)
                overlap = np.minimum(hi,pin.max(0))-np.maximum(lo,pin.min(0))
                if not np.isclose(overlap.min(),0) or overlap.max()<=0:
                    return False
        return np.isclose((key.vertices[:,1]-.5*key.vertices[:,2]).max(),14.72)
    assert fitted()
    parts[-1][1].apply_translation([.02,0,0])
    assert not fitted()
    parts.pop()
    assert not fitted()


def test_tables():
    parts = list(hip())
    def seated():
        top = [m for r,m in parts if r=='upper']
        bottom = [m for r,m in parts if r=='lower']
        return len(top)==len(bottom)==4 and all(np.allclose(a.vertices,b.vertices+[0,.11,0])
                                               for a,b in zip(top,bottom))
    assert seated()
    parts[2][1].apply_translation([0,.03,0])
    assert not seated()


def test_procession():
    parts = [(r,m.bounds) for r,m in builder('kofuku')()]
    assert len(parts)>18000
    for role,n in [('peg',32),('light',16),('lacquer',36)]:
        assert sum(r==role for r,_ in parts)==n
    def clear():
        return not any(np.all(lo<[25,2.8,.60]) and np.all(hi>[-25,.70001,-.60]) for _,(lo,hi) in parts)
    assert clear()
    parts.append(('gate',block(-1,1,.7,3,-2,2).bounds))
    assert not clear()
