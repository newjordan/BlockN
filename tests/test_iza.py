from collections import Counter
import numpy as np
import pytest
from core.architecture.iza import saddle, wheel, K
from core.architecture.timber_monuments import builder


def seated(parts):
    rim,cheek,key = parts
    x,y,z = rim.vertices.T
    bore = (abs(x)<.3)&(abs(z)<.16)
    if not (np.allclose(abs(x[bore]),.16) and np.allclose(abs(z[bore]),.12)
            and np.allclose(abs(y[bore]-4.25),.25)):
        return False
    for mesh,width in ((cheek,.12),(key,.4)):
        x,y,z = mesh.vertices.T
        slot = (abs(x)<.11)&(y>3.7)&(y<4.2)
        if not (slot.sum()==8 and np.allclose(abs(x[slot]),.08) and
                np.allclose(abs(z[slot]),width) and np.allclose(y[slot],
                np.where(y[slot]<3.92,3.82+.13*z[slot],4))):
            return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(3))
def test_damage(axis,index):
    parts = [m for _,m in saddle()]
    assert seated(parts)
    parts[index].apply_translation(.02*axis)
    assert not seated(parts)


def test_cotter():
    rim,cheek,key = [m for _,m in saddle()]
    assert all(m.is_volume for m in (rim,cheek,key))
    assert rim.volume == pytest.approx(4.25*K*.4-.32*.24*.5)
    assert cheek.volume == pytest.approx(1.04*.8*.4+.32*.24*.9-.16*.24*.18)
    assert key.volume == pytest.approx(.16*.18*.8)
    for pull in np.linspace(0,.51,52):
        for z in (-.119,min(.119,.399-pull)):
            section = key.section([0,0,1],[0,0,z+pull])
            assert section.vertices[:,1].min()==pytest.approx(3.82+.13*(z+pull))
            assert section.vertices[:,1].min()>=3.82+.13*z-1e-9


def test_revolution_envelope():
    for role,m in wheel():
        if role!='shaft':
            assert np.linalg.norm(m.vertices[:,:2],axis=1).max()<5.52
            assert abs(m.vertices[:,2]).max()<1.85


def test_cascade():
    n = Counter(r for r,_ in builder('iza')())
    assert n['felloe']==n['saddle']==n['cotter']==144
    assert n['scoop']==72 and n['spoke']==48 and n['flume']==300
    assert n['runner']==24 and n['shake']+n['aspen']==17280
