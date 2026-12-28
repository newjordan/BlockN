import numpy as np
import pytest
from core.architecture.funeiri import cradle_head
from core.architecture.timber_monuments import builder


def test_withdrawal():
    for draw in (0,.12,.24):
        parts = list(cradle_head(draw))
        def seated():
            dogs = [m for r,m in parts if r=='dog']
            if len(dogs)!=2:
                return False
            for dog,saddle in zip(dogs,[m for r,m in parts if r=='saddle']):
                def slope(m,upper):
                    v = m.vertices
                    face = v[v[:,1]>1.4] if upper else v[v[:,1]<m.bounds[1,1]]
                    return np.polyfit(face[:,0],face[:,1],1)
                if not np.allclose(slope(dog,True),slope(saddle,False)):
                    return False
                if not np.allclose(dog.bounds[:,2],saddle.bounds[:,2]):
                    return False
            return True
        assert seated() and np.isclose(parts[-1][1].bounds[1,1],1.72-draw/4)
        parts[0][1].apply_translation([-.08,0,0])
        assert not seated()
        parts.pop(0)
        assert not seated()
    with pytest.raises(ValueError):
        list(cradle_head(.3))


def stock():
    return [(r,m.bounds.copy()) for r,m in builder('funeiri')() if r in ('pad','shiki','stoplog','jamb','bearer')]


@pytest.fixture(scope='module')
def dock():
    p = stock()
    return {k:np.array([b for r,b in p if r==k]) for k,_ in p}


def test_both_cradles(dock):
    pads = dock['pad'].copy()
    assert len(pads)==len(dock['bearer'])==30 and len(dock['shiki'])==64
    def supported():
        for b,p in zip(dock['bearer'],pads):
            if not np.allclose(b.mean(0)[::2],p.mean(0)[::2]):
                return False
            hull = dock['shiki']
            if not any(np.all(h[0,::2]<=p.mean(0)[::2]) and np.all(h[1,::2]>=p.mean(0)[::2]) and
                       np.isclose(h[0,1],p[1,1]) for h in hull):
                return False
        return True
    assert supported()
    pads[-1,:,1] -= .06
    assert not supported()


def test_gate_rebates(dock):
    logs = dock['stoplog'].reshape(2,10,2,3).copy()
    jambs = dock['jamb'].reshape(2,2,2,2,3)
    def closed():
        return (np.allclose(logs[:,:-1,1,1],logs[:,1:,0,1]) and
                np.allclose(logs[:,:,0,2],jambs[:,:,0,1,2][:,:1]) and
                np.allclose(logs[:,:,1,2],jambs[:,:,1,0,2][:,:1]))
    assert closed()
    logs[0,3,:,2] += .1
    assert not closed()
