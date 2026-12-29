from collections import Counter
import numpy as np
import pytest
from core.architecture.kochi_kami import stay, members, screen
from core.architecture.timber_monuments import builder


def fit(parts):
    shaft,bearing,wheel,dog,post = parts
    def seats(m,points):
        for p in points:
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    assert np.allclose(shaft.bounds,[[-.15,-.15,0],[.15,.15,1.3]])
    assert np.allclose(bearing.bounds,[[-.4,-.85,.05],[.4,.4,.65]])
    assert np.allclose(dog.bounds[:,2],[0,1.45])
    seats(post,[[*p[:2],z] for p in dog.vertices for z in (.05,.65)])
    crown = dog.vertices[(dog.vertices[:,1]>-3)&(dog.vertices[:,2]==0),:2]
    assert len(crown)==3
    seats(wheel,[[*p,z] for p in crown for z in (.7,1.16)])
    seats(wheel,[[*(p*3/2.52),.7] for p in crown if abs(p[0])>.01])
    bore = wheel.vertices[np.linalg.norm(wheel.vertices[:,:2],axis=1)<.2]
    assert len(bore)==62
    seats(shaft,[[*p[:2],0] for p in bore])


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in stay(45)]
    fit(parts)
    parts[index].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_index_and_stock():
    for a in range(0,76,15):
        parts = [m for _,m in stay(a)]
        fit(parts)
        _,_,wheel,dog,post = parts
        assert post.volume+dog.volume*.6/1.45==pytest.approx(.8*.6*7.15)
        assert wheel.volume==pytest.approx(.46*np.sin(np.pi/60)/2*(30*(9-.15**2)-12*(9-2.52**2)))
        dog.vertices[dog.vertices[:,1]>-3,1]=-2.52
        with pytest.raises(AssertionError):
            fit(parts)
    with pytest.raises(ValueError):
        list(stay(22))


def test_palace():
    assert builder('kochi_kami') is members
    assert max(np.linalg.norm(m.vertices[:,:2],axis=1).max() for _,m in screen())<7
    c = Counter(role for role,m in members())
    assert c['quadrant']==c['journal']==c['dog']==12
    assert c['washi']+c['indigo']==1872 and c['bamboo']==9360
    assert c['vat']==36 and c['kawara']>=8064
