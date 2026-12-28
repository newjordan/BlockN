from collections import Counter
import trimesh
import numpy as np
import pytest
from core.architecture.kasaboko import carriage
from core.architecture.timber_monuments import builder


def seated(parts):
    for s,i in [(-1,0),(1,21)]:
        shoe,runner,key,hub,tyre = parts[i:i+5]
        x = 2*s
        if not np.allclose([m.bounds.mean(0) for m in parts[i:i+5]],
                [[x,2.55,0],[x,2.58,0],[x,3.1702,0],[3.1*s,1.4,0],[3.1*s,1.4,0]]):
            return False
        for m in (shoe,key):
            a,b,c = m.vertices.T
            mask = (b>3)&(b<3.45)
            if not np.allclose(b[mask],3.24+.12*(.25-c[mask])):
                return False
    return np.allclose(parts[-1].bounds,[[-3.65,1.16,-.24],[3.65,1.64,.24]])


@pytest.mark.parametrize('i',[*range(5),*range(21,26),42])
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(i,delta):
    parts = [m for _,m in carriage()]
    assert seated(parts)
    parts[i].apply_translation(delta)
    assert not seated(parts)


def test_draw():
    parts = [m for _,m in carriage()]
    shoe,runner,key,hub,tyre = parts[:5]
    assert runner.volume == pytest.approx((.8*5-.4*.5)*.76)
    assert shoe.volume == pytest.approx(.8*.9*.56+.4*.5*1.26-.18*.5*.31)
    assert key.volume == pytest.approx(.18*1.84*.31)
    assert tyre.bounds[0,1]==pytest.approx(0)
    assert parts[-1].bounds[1,1]==pytest.approx(shoe.bounds[0,1])
    assert np.linalg.norm(hub.vertices[:,1:]-[1.4,0],axis=1).min()==pytest.approx(.25)
    key.apply_transform(trimesh.transformations.rotation_matrix(np.pi,[0,1,0],[-2,0,0]))
    assert not seated(parts)
    with pytest.raises(ValueError):
        list(carriage(.1))
    free = dict(carriage(1.3,False))
    assert 'draw' not in free and free['shoe'].bounds[1,1]<free['runner'].bounds[0,1]


def test_procession():
    c = Counter(r for r,_ in builder('kasaboko')())
    assert c['draw']==c['tyre']==60 and c['spoke']==960
    assert c['rim']==3360 and c['rib']==4800
    assert c['hashira']==117 and c['kawara']==12288
