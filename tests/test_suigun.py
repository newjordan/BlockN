from collections import Counter
import numpy as np
import pytest
from core.architecture import suigun as s, timber_monuments


def inspect(parts):
    hub,k1,j1,b1,k2,j2,b2,axle = parts
    assert all(m.is_volume for m in parts)
    assert np.isclose(axle.volume,2.4*.32**2-2*.16**2*.32)
    assert np.allclose(axle.bounds,[[-1.2,-.16,-.16],[1.2,.16,.16]])
    for sign,key,journal,bush in [(-1,k1,j1,b1),(1,k2,j2,b2)]:
        assert np.allclose(key.bounds, np.array([[-.08,-.08,-.56],[.08,.08,.56]])+[sign*.68,0,0])
        for x,y,z in key.vertices:
            assert np.linalg.norm(axle.vertices-[x,y,np.sign(z)*.16],axis=1).min()<1e-8
        for y in (-.16,.16):
            for z in (-.16,.16):
                assert np.linalg.norm(hub.vertices-[sign*.6,y,z],axis=1).min()<1e-8
        for m in (journal,bush):
            assert np.allclose(m.bounds[:,0],sign*1.45+np.array([-.25,.25]))
        for v in journal.vertices:
            if np.linalg.norm(v[1:])>.1:
                assert np.isclose(np.linalg.norm(v[1:]),.23)
                assert np.linalg.norm(bush.vertices-v,axis=1).min()<1e-8


@pytest.mark.parametrize('index',range(8))
def test_damage(index):
    p = [m for _,m in s.drum()]
    inspect(p)
    p[index].apply_translation([0,.012,0])
    with pytest.raises(AssertionError):
        inspect(p)


@pytest.mark.parametrize('n',[6,13,22,30,32])
def test_chain(n):
    parts = list(s.boom(n))
    rings = [m for role,m in parts if role=='chain']
    assert len(rings)==2*(n+1)
    for i,m in enumerate(rings[:n+1]):
        assert np.allclose(m.bounds.mean(0),[-5,11.5-.32*i,-18.832])
        assert np.isclose(m.extents[0 if i%2 else 2],.08)
        if i:
            assert np.isclose(rings[i-1].bounds[0,1]+.16,m.bounds[1,1])
    assert np.isclose(parts[0][1].bounds[1,1],rings[n].bounds[0,1])
    assert parts[0][1].bounds[0,1]>0


def test_arsenal():
    c = Counter(r for r,m in timber_monuments.builder('suigun')())
    assert c['barrel']==6 and c['tusk']==12 and c['chain']==126
    assert c['summer']==51 and c['deck']==216 and c['boom']==3
    assert c['hull']==3456 and sum(c.values())>30000
