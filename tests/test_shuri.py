import numpy as np
from core.architecture import shuri
from core.architecture.timber_monuments import builder


def test_dovetail_registration():
    assert builder('shuri') is shuri.members
    parts = list(shuri.dais())
    tails = [m for r,m in parts if r=='tail']
    sockets = [m for r,m in parts if r=='socket']

    def engaged():
        if (len(tails),len(sockets)) != (9,3):
            return False
        for m in sockets:
            for t in tails:
                if not (t.bounds[0,2]<m.bounds[0,2]<m.bounds[1,2]<t.bounds[1,2]):
                    return False
                for p in t.vertices[t.vertices[:,1]<=10.55,:2]:
                    if not np.any(np.linalg.norm(m.vertices[:,:2]-p,axis=1)<1e-7):
                        return False
        return True
    assert engaged()
    tails[3].apply_translation([.03,0,0])
    assert not engaged()
    tails[3].apply_translation([-.03,0,0])
    sockets.pop()
    assert not engaged()


def test_coils():
    coils = [m for r,m in shuri.dragons(3,-16,3,5.4) if r=='coil'][:72]
    def continuous():
        ends = []
        for m in coils:
            degree = np.bincount(m.faces.ravel())
            ends.append(m.vertices[degree==24])
        return len(ends)==72 and all(np.min(np.linalg.norm(a[:,None]-b,axis=2))<1e-7
                                     for a,b in zip(ends,ends[1:]))
    assert continuous()
    coils[24].apply_translation([0,.05,0])
    assert not continuous()


def test_stairwell():
    parts = [(r,m.bounds) for r,m in shuri.hall(False) if r in ('board','joist','header','stair')]
    steps = np.array([b for r,b in parts if r=='stair'])
    def clear():
        return (len(steps)==32 and np.allclose(np.diff(np.r_[3,steps[:,1,1]]),7/32)
                and np.allclose(steps[:-1,1,0],steps[1:,0,0]) and all(
                    not np.any(np.all((steps[:,0,[0,2]]<b[1,[0,2]]) &
                                      (steps[:,1,[0,2]]>b[0,[0,2]]),axis=1))
                    for r,b in parts if r!='stair'))
    assert clear()
    parts.append(('board',np.array([[5,9.84,5],[8,10,7]])))
    assert not clear()
