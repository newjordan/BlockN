from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.asante_adae import fork, pavilion
from core.architecture.timber_monuments import builder


def check(parts):
    cheeks,beam,left,right = parts
    for s,key in ((-1,left),(1,right)):
        for x,z in product((s*.14,s*.34),(-.5,-.26,.26,.5)):
            for mesh,u in ((cheeks,z),(key,np.sign(z)*.82)):
                for y in (.6,.8+s*.09*u):
                    assert np.linalg.norm(mesh.vertices-[x,y,u],axis=1).min()<1e-9
    assert np.allclose(beam.bounds,[[-.74,0,-.26],[.74,.6,.26]])


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in fork()]
    parts[i].apply_translation(.05*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts)


def test_fit():
    parts = [m for _,m in fork()]
    check(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1+.48+1.48*.6*.52+2*.2**2*(1.64-.48))


def test_vertical_path():
    stock = list(pavilion())
    for r,m in stock:
        if r=='post':
            x,y,z = m.bounds[0]
            assert any(role in ('board','joist') and np.isclose(b.bounds[1,1],y)
                       and np.all(b.bounds[0,::2] <= [x,z])
                       and np.all(b.bounds[1,::2] >= [x+.4,z+.4]) for role,b in stock)
            assert any(role=='crotch' and np.allclose(b.bounds[0],m.bounds[1]-[.9,0,.9])
                       for role,b in stock)


def test_court():
    counts = Counter(r for r,_ in builder('asante_adae')())
    assert counts['post']==counts['crotch']==counts['jade']==counts['amber']==96
    assert counts['rib']==1536 and counts['span']==48
    assert sum(counts[k] for k in ('straw','honey','reed'))==24576
