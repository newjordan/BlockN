import numpy as np
from core.architecture import uto
from core.architecture.timber_monuments import builder


def test_drawbore():
    assert builder('uto') is uto.members
    parts = list(uto.corner())
    assert all(m.is_volume for _,m in parts)
    cheeks = [m for r,m in parts if r=='cheekpost']
    tongue,peg = parts[-2][1],parts[-1][1]

    def seated():
        for piece,offset in zip([*cheeks,tongue],[0,0,.005]):
            hole = piece.vertices[4:8,:2]
            if not np.allclose(hole.mean(0),[offset,0]):
                return False
            for z in piece.bounds[:,2]:
                face = peg.vertices[np.isclose(peg.vertices[:,2],z),:2]
                if len(face)!=4 or np.max(abs(face-hole.mean(0)))>.040001:
                    return False
        return len(cheeks)==2
    assert seated()
    peg.apply_translation([.01,0,0])
    assert not seated()
    peg.apply_translation([-.01,0,0])
    tongue.apply_translation([-.005,0,0])
    assert not seated()


def test_open_drops():
    parts = list(uto.wing())
    aprons = [m.bounds for r,m in parts if r=='apron']
    arms = [m.bounds for r,m in parts if r=='outrigger']
    assert len(aprons)==3

    def clear():
        for a in aprons:
            x = a[:,0].mean()
            if sum(abs(b[:,0].mean()-x)<1.5 and b[1,1]==a[0,1] and b[1,2]==-4.1 for b in arms)!=2:
                return False
            for _,m in parts:
                l,h = m.bounds
                if l[0]<x<h[0] and l[2]<-5<h[2] and l[1]<12.5:
                    return False
        return True
    assert clear()
    parts.append(('obstruction',uto.block(9,14,11.8,12,-6,-4)))
    assert not clear()
    parts.pop()
    arms.pop()
    assert not clear()


def test_turret():
    parts = list(uto.turret())
    assert sum(r=='peg' for r,_ in parts)==20
    steps = [m.bounds for r,m in parts if r=='tread']

    def climbs():
        return len(steps)==80 and np.allclose([b[1,1] for b in steps],8+np.arange(1,81)*.2)
    assert climbs()
    steps.pop(39)
    assert not climbs()
