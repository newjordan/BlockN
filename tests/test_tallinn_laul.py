from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tallinn_laul import splice, arch, level, members
from core.architecture.timber_monuments import builder


def inspect(parts):
    for s,key in zip((-1,1),parts[2:]):
        for m,d in [(parts[0],.38),(parts[1],.38),(key,.61)]:
            for x,z in product((.52,.78),(-d,d)):
                for y in ((-.14,.14) if m is key else ((.14,) if m is parts[0] else (-.14,))):
                    assert np.linalg.norm(m.vertices-[s*x,y,z],axis=1).min()<1e-8
    for m in parts[:2]:
        for x,z in product((-.52,.2,.78,1.5),(-.38,.38)):
            assert np.linalg.norm(m.vertices-[x,-.32,z],axis=1).min()<1e-8


@pytest.mark.parametrize('index,axis',list(product(range(4),range(3))))
def test_damage(index,axis):
    parts = [m for _,m in splice()]
    inspect(parts)
    parts[index].apply_translation(np.eye(3)[axis]*.07)
    with pytest.raises(AssertionError):
        inspect(parts)


def test_hook_loss():
    parts = [m for _,m in splice()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*1.6*.76+2*.26*.28*.46)
    v = parts[0].vertices
    v[np.isclose(v[:,1],-.32)&(v[:,0]>.7),1] += .12
    with pytest.raises(AssertionError):
        inspect(parts)


@pytest.mark.parametrize('i,z',list(product(range(-3,4),(1,16,31))))
def test_seating(i,z):
    parts = list(arch(i,z))
    ribs = np.vstack([m.vertices for r,m in parts if r=='rib'])
    for r,m in parts:
        if r in ('mast','east','west'):
            for x,y,w in m.vertices:
                if (r=='mast' and y>.6) or (abs(x)==2 and np.isclose(abs(y-level(i,w)),.8)):
                    assert np.linalg.norm(ribs-[x,y,w],axis=1).min()<1e-8
        if r=='strut':
            x,y,w = m.vertices[np.isclose(m.vertices[:,1],m.bounds[1,1])].mean(0)
            assert y==pytest.approx(level(i,w)-.126*(abs(x)-2)**2-.8)


def test_choirs():
    assert builder('tallinn_laul') is members
    c = Counter(r for r,_ in members())
    assert c['west']==c['east']==77 and c['key']==154
    assert c['rib']==3080 and c['seat']==4704 and c['bell']==329
