from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hita_gion import members, movement, rim_lift
from core.architecture.timber_monuments import builder


def contact(parts,a,i):
    cam,bow,slider,guide = parts
    v = cam.vertices
    c,s = np.cos(a),np.sin(a)
    local = v[:,1:] @ [[c,-s],[s,c]]
    bore = local[np.linalg.norm(local,axis=1)<.3]
    assert len(bore)==128 and np.allclose(abs(bore).max(1),.14)
    assert np.allclose(cam.bounds[:,0],[-.19,.19])
    h = rim_lift(a+i*np.pi/2)
    assert np.allclose(bow.bounds,[[-.23,h-.8,-1],[.23,h+.8,1]])
    assert np.allclose(slider.bounds,[[-.11,h+.8,-.13],[.11,h+2.46,.13]])
    assert np.allclose(guide.bounds,[[-.8,1.3,-.34],[.8,1.7,.34]])
    for x,y,z in product((-.11,.11),(1.3,1.7),(-.13,.13)):
        assert np.linalg.norm(guide.vertices-[x,y,z],axis=1).min()<1e-9
    inner = bow.vertices[abs(bow.vertices[:,2])==.88,1]
    inner = inner[abs(inner-h)<.7]
    assert v[:,1].max()==pytest.approx(inner.max())
    assert -1e-9<=v[:,1].min()-inner.min()<.0016
    assert abs(v[:,2]).max()<.88
    assert slider.bounds[0,1]<1.3<1.7<slider.bounds[1,1]


@pytest.mark.parametrize('j',range(65))
def test_return(j):
    a = j*np.pi/32.5
    contact([m for _,m in movement(a,j%4)],a,j%4)


@pytest.mark.parametrize('j,d',list(product(range(4),range(3))))
def test_damage(j,d):
    parts = [m for _,m in movement(.31)]
    parts[j].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        contact(parts,.31,0)


def test_loose_drive():
    with pytest.raises(AssertionError):
        contact([m for _,m in movement(0,bore=.16)],0,0)


def test_palace():
    assert builder('hita_gion') is members
    n = Counter(r for r,_ in members())
    assert n['shaft']==30 and n['cam']==n['slider']==n['mask']==150
    assert n['lamp']==1440 and n['kawara']==39960
