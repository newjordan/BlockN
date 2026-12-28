import numpy as np
from core.architecture.mireuk import corner, face, members


def seated(parts):
    if len(parts)!=3:
        return False
    base,left,right = [m for _,m in parts]
    for m,x,h in [(left,-.2,.28),(right,.2,.52)]:
        if not np.allclose(m.bounds[:,0],[x-.2,x+.2]):
            return False
        for z in (-.4,.4):
            for u in (x-.2,x+.2):
                for mesh in (base,m):
                    if not np.any(np.all(np.isclose(mesh.vertices,[u,h,z]),axis=1)):
                        return False
    return True


def test_stepped_lap():
    p = list(corner())
    assert all(m.is_volume for _,m in p) and seated(p)
    assert not seated(p[:-1])
    p[2][1].apply_translation([0,-.1,0])
    assert not seated(p)


def supported(beams):
    return all(any(b[0,0]<x<b[1,0] and b[0,2]<-14.5 and b[1,2]==-5
                   and np.allclose(b[:,1],[7.3,7.85]) for b in beams) for x in range(-8,9))


def test_balcony():
    beams = [m.bounds.copy() for r,m in face(16,0) if r=='outrigger']
    assert supported(beams) and not supported(beams[1:])
    beams[0][:,1] -= .3
    assert not supported(beams)


def test_open_shaft():
    parts = [(r,m) for r,m in members() if r in ('tail','board','mast','rail','coretie','outrigger')]
    assert sum(r=='tail' for r,m in parts)==20
    assert sum(r=='mast' for r,m in parts)==80
    def clear():
        return all(np.max(np.maximum(m.bounds[0,[0,2]],-m.bounds[1,[0,2]]))>=5 for _,m in parts)
    assert clear()
    next(m for r,m in parts if r=='board').apply_translation([0,0,.3])
    assert not clear()
