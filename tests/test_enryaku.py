import numpy as np
from core.architecture import enryaku
from core.architecture.timber_monuments import builder


def test_locked_pendants():
    parts = list(enryaku.rank(0))
    stems = [m for r,m in parts if r=='pendant']
    pins = [m for r,m in parts if r=='cotter']
    cheeks = [m.bounds for r,m in parts if r=='cheek']
    def locked():
        if len(cheeks)!=2 or len(pins)!=len(stems) or len(stems)!=17:
            return False
        for stem,pin in zip(stems,pins):
            for v in pin.vertices[:,:2]:
                if np.min(np.linalg.norm(stem.vertices[:,:2]-v,axis=1))>1e-7:
                    return False
            for i,b in enumerate(cheeks):
                if not np.allclose([b[1,1],b[1-i,2]], [pin.bounds[0,1],stem.bounds[i,2]]):
                    return False
                if not pin.bounds[0,2]<b[0,2]<b[1,2]<pin.bounds[1,2]:
                    return False
        return True
    assert locked()
    pins[8].apply_translation([.015,0,0])
    assert not locked()
    pins[8].apply_translation([-.015,0,0])
    assert locked()
    cheeks.pop()
    assert not locked()


def test_cloister_ascent():
    for x in (-21,21):
        steps = [m.bounds.copy() for r,m in enryaku.cloister(x) if r=='tread']
        def continuous():
            return len(steps)==10 and np.allclose([b[1,1] for b in steps],3+.2*np.arange(1,11)) and all(
                np.isclose(steps[j][0,2],steps[j+1][1,2]) for j in (0,1,2,3,5,6,7,8))
        assert continuous()
        steps[3][:,2] += .1
        assert not continuous()


def test_descent_clearance():
    parts = [(r,m.bounds) for r,m in builder('enryaku')()]
    stairs = [b for r,b in parts if r=='tread' and b[0,0]==-3]
    assert len(stairs)==15 and np.allclose([b[1,1] for b in stairs],3-.2*np.arange(15))
    bounds = np.array([b for _,b in parts])
    def clear():
        return all(not np.any(np.all((bounds[:,0]<[2.9,b[1,1]+2.2,b[1,2]-.001]) &
                   (bounds[:,1]>[-2.9,b[1,1]+.001,b[0,2]+.001]),axis=1)) for b in stairs)
    assert clear()
    bounds[0,1,1] = 1
    assert not clear()
