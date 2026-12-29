from collections import Counter
import numpy as np
import pytest
from core.architecture.orava_zima import crown, fold, spin, _U, _W
from core.architecture.timber_monuments import builder


def check(parts):
    beam,post,key = parts
    assert beam.bounds==pytest.approx(np.array([[-4.5,0,-.36],[1,.64,.36]]))
    assert post.bounds==pytest.approx(np.array([[-.36,-7,-.36],[.36,1.1,.36]]))
    x,y,z = key.vertices.T
    assert abs(x)==pytest.approx(.11)
    assert abs(z)==pytest.approx(.68)
    assert y==pytest.approx(np.where(y<.7,.64,.86+.13*z))
    for a in (-.11,.11):
        for b in (-.14,.14):
            for c in (.64,.86+.13*b):
                assert np.linalg.norm(post.vertices-[a,c,b],axis=1).min()<1e-10


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in crown(10,14)]
    check(parts)
    parts[index].apply_translation(.047*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(parts)


@pytest.mark.parametrize('r,h,rise',[(10,14,11),(22,26,22)])
def test_frame(r,h,rise):
    beam,post,key = [m for _,m in crown(r,h)]
    assert beam.volume+.52*.28*.64==pytest.approx((r/2+.5)*.72*.64)
    assert post.volume+key.volume*.28/1.36==pytest.approx(.72**2*h/2+.52*.28*1.1)
    for i in range(8):
        a = fold(r,h,rise,_U,_W-1,0,.14).apply_transform(spin(i*np.pi/4))
        b = fold(r,h,rise,_U,_W,0,.14).apply_transform(spin((i+1)*np.pi/4))
        np.testing.assert_allclose(a.vertices[_W==0],b.vertices[_W==1],atol=1e-10)


def test_procession():
    c = Counter(role for role,_ in builder('orava_zima')())
    assert c['queen']==c['tusk']==c['straining']==64
    assert c['king']==8 and c['pew']==240 and c['rib']==832
    assert sum(c[k] for k in ('snow','slate','shake','copper'))==46081
