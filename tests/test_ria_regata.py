from collections import Counter
import numpy as np
import pytest
from core.architecture.ria_regata import cradle, bay
from core.architecture.timber_monuments import builder


def fit(parts):
    pin = parts[-1].vertices
    if not np.allclose(parts[-1].bounds[:,2],[-.65,.65]):
        return False
    for m,zs,h in zip(parts, [(-.48,-.22),(.22,.48),(-.18,.18)], [0,0,.008]):
        if not np.allclose(m.bounds[:,2],zs):
            return False
        for z in zs:
            ring = m.vertices[np.isclose(m.vertices[:,2],z),:2]
            if np.isclose(np.linalg.norm(ring-[0,h],axis=1),.1).sum()!=64:
                return False
            if abs(z)<.4:
                shaft = pin[np.isclose(pin[:,2],z),:2]
                if np.isclose(np.linalg.norm(shaft-[0,h],axis=1),.1).sum()!=64:
                    return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.008)
def test_damage(index,delta):
    parts = [m for _,m in cradle()]
    assert fit(parts)
    parts[index].apply_translation(delta)
    assert not fit(parts)


def test_wave():
    prev = None
    for i in range(-24,24):
        roof = [m.vertices for role,m in bay(i) if role in ('blue','tile','trim')]
        grid = np.array(roof).reshape(48,8,8,3)
        if prev is not None:
            assert np.allclose(prev,grid[:,0,:4])
        prev = grid[:,-1,4:]


def test_regatta():
    c = Counter(role for role,_ in builder('ria_regata')())
    assert c['mast']==192 and c['drawpin']==48 and c['pile']==480
    assert c['rib']==4608 and c['seat']==1440+480 and c['thwart']==60
