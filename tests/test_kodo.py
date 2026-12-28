from collections import Counter
import numpy as np
import pytest
from core.architecture import kodo
from core.architecture.timber_monuments import builder


def engaged(parts):
    rod = next(m for r,m in parts if r=='rod')
    if rod.euler_number != -4:
        return False
    for r,m in parts:
        if r=='pin':
            d = np.linalg.norm(rod.vertices[:,:2]-m.centroid[:2],axis=1)
            if np.isclose(d,.0552).sum()!=16 or not np.isclose(m.centroid[2],rod.centroid[2]):
                return False
    return True


@pytest.mark.parametrize('angle',range(0,91,10))
def test_parallel_motion(angle):
    parts = list(kodo.register(angle))
    assert engaged(parts)
    hubs = [m.centroid for r,m in parts if r=='hub']
    pins = [m.centroid for r,m in parts if r=='pin']
    t = np.radians(angle)
    assert np.allclose(np.subtract(pins,hubs),[.34*np.cos(t),.34*np.sin(t),1.84])


@pytest.mark.parametrize('role',['pin','rod'])
def test_seized(role):
    parts = list(kodo.register(48))
    next(m for r,m in parts if r==role).apply_translation([.08,0,0])
    assert not engaged(parts)


@pytest.mark.parametrize('role',['drive','crank','drivekey','pin','capnut'])
def test_keeper(role):
    parts = dict(kodo.blade())
    def fits():
        d,c,k,p,b = (parts[r] for r in ('drive','crank','drivekey','pin','capnut'))
        def through(socket,stock,axes):
            return all(np.isclose(socket.vertices[:,axes],v).all(1).any() for v in stock.bounding_box.vertices[:,axes])
        return (d.euler_number==c.euler_number==0 and through(d,k,[1,2]) and through(c,d,[0,1])
                and np.allclose([k.bounds[0,2],p.bounds[0,2],b.bounds[0,2]],
                                [c.bounds[1,2],c.bounds[1,2],p.bounds[1,2]]))
    assert fits()
    parts[role].apply_translation([0,.05,.05])
    assert not fits()


def test_precinct():
    counts = Counter(r for r,m in builder('kodo')())
    assert counts['rod']==160 and counts['crank']==counts['drivekey']==480
    assert counts['tread']==480 and counts['bronze']==10
    assert counts.total()>35000
