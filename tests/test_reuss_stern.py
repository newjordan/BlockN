from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.reuss_stern import bent, crossing, arch
from core.architecture.timber_monuments import builder


def fit(parts,slope):
    beam,left,a,right,b = parts
    for s,post,key in [(-1,left,a),(1,right,b)]:
        for x,y,z in product((-.24,.24),(21,22),(-.24,.24)):
            for m in (beam,post):
                assert np.linalg.norm(m.vertices-[x,y,s*3.7+z],axis=1).min()<1e-8
        for x,z in product((-.24,.24),(-.11,.11)):
            for y in (22,22.25+s*slope*x):
                assert np.linalg.norm(post.vertices-[x,y,s*3.7+z],axis=1).min()<1e-8
        for x,z in product((-.76,.76),(-.11,.11)):
            for y in (22,22.25+s*slope*x):
                assert np.linalg.norm(key.vertices-[x,y,s*3.7+z],axis=1).min()<1e-8


@pytest.mark.parametrize('slope',[.05,.12,.2])
def test_forelocks(slope):
    parts = [m for _,m in bent(19,slope)]
    fit(parts,slope)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,0,2,0,2]
    assert sum(m.volume for m in parts)==pytest.approx(.8*9.2+2*(2*.8**2+.55*.48**2+1.04*.22*.25))


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in bent(19)]
    parts[i].apply_translation(.06*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.12)


def test_arch_bearings():
    for role,m in crossing():
        if role not in ('web','chord'):
            continue
        for x in m.bounds[:,0]:
            y = m.vertices[m.vertices[:,0]==x,1]-arch(round((x-9)/4))
            assert y.min()>=-1e-8 and y.max()<=3+1e-8
            assert min(abs(y-.6).min(),abs(y-2.4).min())<1e-8


def test_stern():
    c = Counter(r for r,m in builder('reuss_stern')())
    assert c['summer']==39 and c['spandrel']==c['forelock']==c['node']==78
    assert c['web']==c['chord']==144 and c['spindle']==1008
    assert c['rafter']==78 and c['king']==39
