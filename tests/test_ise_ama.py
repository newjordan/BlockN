from collections import Counter
import numpy as np
import pytest
from core.architecture.ise_ama import hoist
from core.architecture.timber_monuments import builder


def inspect(parts,a):
    d,b,k = parts
    for m in parts:
        assert m.is_volume and m.area_faces.min()>1e-8
        y,z = m.vertices[:,1:].copy().T
        m.vertices[:,1] = y*np.cos(a)+z*np.sin(a)
        m.vertices[:,2] = z*np.cos(a)-y*np.sin(a)
    assert np.allclose(d.bounds,[[-1.4,-.8,-.8],[1.4,.8,.8]])
    assert np.allclose(b.bounds,[[-2.3,-.25,-.25],[2.3,.25,.25]])
    assert np.allclose(k.bounds,[[-1.6,.16,-.09],[1.6,.42,.09]])
    for m,y in [(d,.42),(b,.16)]:
        for x in m.bounds[:,0]:
            for z in k.bounds[:,2]:
                assert np.min(np.linalg.norm(m.vertices-[x,y,z],axis=1))<1e-9
    area = 8*.8**2*np.tan(np.pi/8)
    assert sum(m.volume for m in parts)==pytest.approx(area*2.8+.25*1.8+.17*.18*.4-.09*.18*1.4)


@pytest.mark.parametrize('a',[-2,0,1.25,2])
@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(a,i,axis):
    parts = [m for _,m in list(hoist(a))[:3]]
    inspect([m.copy() for m in parts],a)
    parts[i].apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        inspect(parts,a)


def test_opposed_falls():
    for a in np.linspace(-2,2,41):
        stock = list(hoist(a))
        base,weight = (dict(stock)[r].bounds[0,1] for r in ('base','weight'))
        assert base+weight==pytest.approx(-12)
        assert base==pytest.approx(-6-a)
        for r,m in stock:
            if r in ('weight','base','rim','reed'):
                assert np.abs(m.vertices[:,0]).max()<2.8
                assert m.bounds[1,1]<-1


def test_court():
    c = Counter(r for r,_ in builder('ise_ama')())
    assert c['drum']==c['feather']==c['weight']==c['base']==9
    assert c['hashira']==108 and c['kusabi']==216
    assert c['kawara']==17280 and c['rafter']==8640
