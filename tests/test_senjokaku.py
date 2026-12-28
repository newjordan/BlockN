from collections import defaultdict
import numpy as np
from core.architecture.senjokaku import ceiling, X, Z, ema
from core.architecture.timber_monuments import builder


def test_laps():
    p = defaultdict(list)
    for r,m in ceiling():
        if r in ('crosscomb','spine'):
            p[r].append(m)

    def meshed():
        for name,axis,lines,slots in [('crosscomb',0,Z,X),('spine',2,X,Z)]:
            if len(p[name])!=len(lines):
                return False
            for m,c in zip(p[name],lines):
                v = m.vertices
                knees = v[np.isclose(v[:,1],10.8)]
                if not (m.is_volume and np.allclose(m.bounds[:,2-axis],[c-.12,c+.12])
                        and np.allclose(np.sort(knees[:,axis]),np.repeat(
                            np.ravel(np.array(slots)[:,None]+[-.12,.12]),2))):
                    return False
                expected = .24*(.4*(slots[-1]*2+.8)-len(slots)*.24*.2)
                if not np.isclose(m.volume,expected):
                    return False
        return True
    assert meshed()
    rail = p['spine'].pop()
    assert not meshed()
    p['spine'].append(rail.apply_translation([0,0,.05]))
    assert not meshed()


def test_picture():
    parts = list(ema(0,0))
    def hangs():
        return all(np.allclose(m.bounds[:,1],[parts[4][1].bounds[1,1],10])
                   for r,m in parts if r=='cord')
    assert hangs()
    parts[0][1].apply_translation([0,-.1,0])
    assert not hangs()


def test_hillside():
    p = defaultdict(list)
    for r,m in builder('senjokaku')():
        p[r].append(m.bounds.copy())
    assert len(p['tatami'])==1000 and len(p['silk'])==45 and len(p['lacquer'])==320
    assert len(p['kusabi'])==1980 and len(p['mast'])==99
    def founded():
        for i,(a,b) in enumerate(p['mast']):
            c,d = p['shoe'][i]
            e,f = p['beam'][i//11]
            if not (np.allclose([d[1],b[1]],[a[1],e[1]]) and
                    np.all(c[[0,2]]<a[[0,2]]) and np.all(d[[0,2]]>b[[0,2]])):
                return False
        return True
    assert founded()
    p['shoe'][98][:,1] -= .15
    assert not founded()
