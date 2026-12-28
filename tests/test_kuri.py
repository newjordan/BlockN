import numpy as np
from core.architecture import kuri
from core.architecture.timber_monuments import builder


def test_straps():
    parts = list(kuri.bent(0))+list(kuri.crane())
    pin = next(m for r,m in parts if r=='pin')
    tie = next(m for r,m in parts if r=='nuki')
    straps = [m for r,m in parts if r=='strap']

    def carried():
        l,h = pin.bounds
        return (len(straps)==2 and np.isclose(tie.bounds[1,1],l[1]) and
                all(np.allclose(np.sort(m.vertices[4:8,:2],axis=0)[[0,-1]],pin.bounds[:,:2])
                    and l[2]<m.bounds[0,2]<m.bounds[1,2]<h[2] for m in straps))
    assert carried()
    pin.apply_translation([0,0,.16])
    assert not carried()
    pin.apply_translation([0,0,-.16])
    straps.pop()
    assert not carried()


def test_flue():
    assert builder('kuri') is kuri.members
    parts = list(kuri.roof())
    assert len(parts)>12000
    def open_slot():
        return not any(l[0]<1.5 and h[0]>-1.5 and l[2]<18 and h[2]>-18 and l[1]<20.9 and h[1]>18
                       for _,m in parts for l,h in [m.bounds])
    assert open_slot()
    parts.append(('plug',kuri.block(-2,2,19,20,-17,17)))
    assert not open_slot()


def test_bevels():
    parts = list(kuri.bent(0))
    props = [m for r,m in parts if r=='strut']
    def seated():
        return len(props)==6 and all(np.isclose(m.bounds[0,1],7.61) and
            np.allclose(np.sort(abs(m.vertices[:,0])+m.vertices[:,1])[-4:],20) for m in props)
    assert seated()
    props[1].apply_translation([.12,0,0])
    assert not seated()
