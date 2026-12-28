from collections import Counter
import numpy as np
import pytest
from core.architecture.kanrantei import saddle, fan
from core.architecture.timber_monuments import builder


def seated(parts):
    fork,heel,toe = parts
    slot = fork.vertices[np.isclose(fork.vertices[:,1],-1.1) &
                         np.isclose(abs(fork.vertices[:,0]),.22)]
    if len(slot)!=4:
        return False
    for m in (heel,toe):
        if not np.allclose(m.bounds[:,0],
                           [slot[:,0].min(),slot[:,0].max()]):
            return False
        if not np.isclose(m.bounds[:,2].mean(),slot[:,2].mean()):
            return False
    a = heel.vertices[heel.vertices[:,1]>heel.bounds[0,1]+.001]
    b = toe.vertices[toe.vertices[:,1]<toe.bounds[1,1]-.001]
    return (np.isclose(heel.bounds[0,1],slot[0,1]) and
            np.linalg.norm(a[:,None]-b,axis=2).min(1).max()<1e-9)


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,shift):
    parts = [m for _,m in saddle()]
    assert seated(parts)
    parts[index].apply_translation(.04*shift)
    assert not seated(parts)


def test_drive():
    fork,heel,toe = [m for _,m in saddle()]
    assert all(m.is_volume for m in (fork,heel,toe))
    assert fork.volume==pytest.approx((.88*5.84-.44*.94)*.72)
    assert heel.volume+toe.volume==pytest.approx(.44*1.12*.36)
    def seam(m,upper):
        v = m.vertices
        face = v[v[:,1]<-.741] if upper else v[v[:,1]>-1.099]
        return np.poly1d(np.polyfit(face[:,2],face[:,1],1))
    low,high = seam(heel,False),seam(toe,True)
    for d in np.linspace(0,.56,57):
        z = np.linspace(d-.56,.56-d,21)
        assert np.allclose(high(z+d)-low(z-d),.42*d)


def test_fan():
    parts = list(fan())
    for r,m in parts:
        if r!='spoke':
            continue
        u = m.centroid[0]/8.5
        for role,seat in parts:
            if role!='toe':
                continue
            v = seat.vertices
            x = v[:,0]-u*(5-(v[:,2]+7)*.35)
            if abs(x.mean())<1:
                assert np.allclose(abs(x),.22)
                assert seat.bounds[1,1]==pytest.approx(m.bounds[0,1])
        for role,board in parts:
            if role=='plank':
                assert board.bounds[0,1]==pytest.approx(m.bounds[1,1])
                assert board.bounds[1,0]>=abs(u)*(5-(board.bounds[0,2]+7)*.35)+.22


def test_complex():
    c = Counter(r for r,_ in builder('kanrantei')())
    assert c['fork']==c['heel']==c['toe']==105
    assert c['spoke']==21 and c['plank']==240 and c['walk']==64
    assert c['kawara']==22*(3*198+162)
