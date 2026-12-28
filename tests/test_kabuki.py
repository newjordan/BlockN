import numpy as np
import pytest
from core.architecture.kabuki import lifts, revolve, auditorium


def stock(parts):
    result = {}
    for role, mesh in parts:
        result.setdefault(role, []).append(mesh)
    return result


@pytest.mark.parametrize('angle',[0,.3])
def test_rotating_bearings(angle):
    p = stock(revolve(angle))
    def radius(m):
        return np.linalg.norm(m.vertices[:,[0,2]]-[0,10],axis=1)
    swept = max(radius(m).max() for m in p['turntable'])
    assert min(radius(m).min() for m in p['apron'])*np.cos(np.pi/48)>swept
    def supported(wheels):
        centers = np.array([w.bounds.mean(0) for w in wheels])
        return all(any(np.linalg.norm(c[[0,2]]-m.bounds.mean(0)[[0,2]])<.15
                       for c in centers) for m in p['race'][::2])
    assert supported(p['roller'])
    assert not supported(p['roller'][1:])
    for wheel in p['roller']:
        assert np.allclose(wheel.bounds[:,1],[p['race'][0].bounds[1,1],p['rim'][0].bounds[0,1]])


def test_seri_stroke():
    for rise in (-2,0,1):
        p = stock(lifts(rise))
        def clear(fixed):
            for role in ('seri','slider','yoke'):
                for m in p[role]:
                    for f in fixed:
                        if (np.minimum(m.bounds[1],f.bounds[1])-np.maximum(m.bounds[0],f.bounds[0])>1e-7).all():
                            return False
            return True
        assert clear(p['wing']+p['guide']+p['stilt'])
        assert not clear([p['wing'][0].copy().apply_translation([1, rise, 0])])
    with pytest.raises(ValueError):
        list(lifts(2))


def test_flower_path():
    p = stock(auditorium())
    def connected(boards):
        return sum(m.volume for m in boards)==pytest.approx(22*2*.16) and all(
            np.allclose(m.bounds[:,1:],[[2.84,-18],[3,4]]) for m in boards)
    assert connected(p['hanamichi'])
    assert not connected(p['hanamichi'][1:])
    assert len(p['partition'])==108
