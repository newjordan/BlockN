import numpy as np
from core.architecture.hozo_in import course, stair
from core.architecture.timber_monuments import builder


def test_reversing_seats():
    for i in (0,1,12,13):
        logs = list(course(i))
        def fitted():
            for sx in (-1,1):
                for sz in (-1,1):
                    for role in ('aze','side'):
                        for x in (8.72,9):
                            for z in (5.72,6):
                                y = 6+.36*i+.18+(-1)**i*.5*(x-8.86)
                                if not any(np.any(np.all(np.isclose(m.vertices,[sx*x,y,sz*z]),axis=1))
                                           for r,m in logs if r==role):
                                    return False
            return True
        assert fitted()
        log = logs.pop()
        assert not fitted()
        logs.append(log)
        log[1].apply_translation([0,.05,0])
        assert not fitted()


def test_flight():
    steps = [m for r,m in stair() if r=='tread']
    def continuous():
        return len(steps)==30 and np.allclose(steps[-1].bounds[1],[3,6,-12]) and all(
            np.allclose(a.bounds[1,1:],b.bounds[0,1:]) for a,b in zip(steps,steps[1:]))
    assert continuous()
    steps[9].apply_translation([0,-.1,0])
    assert not continuous()


def test_vaults():
    parts = list(builder('hozo_in')())
    assert sum(r=='case' for r,m in parts)==900
    assert sum(r=='spire' for r,m in parts)==2
    legs = [m for r,m in parts if r=='stilt']
    beams = [m.bounds for r,m in parts if r=='girder']
    def bearing():
        return all(any(np.isclose(b[0,1],m.bounds[1,1]) and b[0,0]<m.centroid[0]<b[1,0]
                       for b in beams) for m in legs)
    assert bearing()
    legs[0].apply_translation([.6,0,0])
    assert not bearing()
