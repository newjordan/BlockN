from collections import Counter
import numpy as np
import pytest
from core.architecture.miyajima import retainer, stage
from core.architecture.timber_monuments import builder


def registered(parts):
    guide,a,b,key,web,h,k,l,r = parts
    x,y,z = guide.bounds.mean(0)
    top = guide.bounds[1,1]
    def at(mesh,offset):
        return np.allclose(mesh.bounds.mean(0),[x,top,z]+np.array(offset))
    return (at(a,[0,.31,-.17]) and at(b,[0,.31,.17]) and
            at(key,[0,.1608,0]) and at(web,[0,.3908,0]) and
            at(h,[-.13,-.15,-.41]) and at(k,[-.13,-.15,.41]) and
            at(l,[-.46,-.15,0]) and at(r,[.46,-.15,0]))


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('piece',range(9))
def test_damage(piece,axis):
    joint = [m for _,m in retainer(.6)]
    assert registered(joint)
    joint[piece].apply_translation(.08*axis)
    assert not registered(joint)


@pytest.mark.parametrize('lift',[0,.3,.6])
def test_travel(lift):
    stock = [m for _,m in stage(lift)]
    for j in range(8):
        guide,a,b,key,web,h,k,l,r = stock[74+9*j:83+9*j]
        for eye in (l,r):
            assert key.bounds[0,1]-eye.bounds[1,1]==pytest.approx(.6-lift)
            assert abs(eye.centroid[0]-guide.centroid[0])-.18-.24==pytest.approx(.04)
        for horn in (h,k):
            assert abs(horn.centroid[2]-guide.centroid[2])-.13-.24==pytest.approx(.04)
        # Match the inclined interface at both exits of the mortise.
        for x in web.bounds[:,0]:
            roof = key.vertices[key.vertices[:,1]>.6]
            p,q = roof[roof[:,0].argsort()[[0,-1]]]
            assert web.vertices[web.vertices[:,0]==x,1].min()==pytest.approx(np.interp(x,[p[0],q[0]],[p[1],q[1]]))
    with pytest.raises(ValueError):
        list(retainer(.61))


def test_court():
    c = Counter(role for role,m in builder('miyajima')())
    assert c['stop']==8 and c['eye']==16 and c['pontoon']==20
    assert c['post']==2 and c['outrigger']==4 and c['spire']==2
    assert c['kawara']>14000 and c['deck']>2000
