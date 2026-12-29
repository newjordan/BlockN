from collections import Counter
from math import sin,cos,pi
import numpy as np
import pytest
from core.architecture.sagardotegi import ladder,press
from core.architecture.timber_monuments import builder


def fit(parts,h,a):
    def vertex(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9
    for i,s in enumerate((-1,1)):
        vertex(parts[4*i],[.5,2.5,s*.51])
        for j in range(3):
            for z in (.51,1.11):
                vertex(parts[4*i+j+1],[.218,3+j,s*z])
        for r,z in ((.14,-1.25),(.14,-1.11),(.39,-1.11)):
            vertex(parts[12+i],[0,h-s*r,z])
            vertex(parts[11],[r if z==-1.25 else .14,h,z])
        for j,r in ((8,.218),(8,.5),(9,.5),(10,-.5)):
            b = 0 if r==.218 else .5
            vertex(parts[j],[r*cos(a)-b*sin(a),h+r*sin(a)+b*cos(a),s*.5])
        vertex(parts[11],[.215,h,s*1.11])


@pytest.mark.parametrize('i',range(14))
@pytest.mark.parametrize('axis',range(3))
def test_damage(i,axis):
    parts = [m for _,m in ladder(4,.12)]
    fit(parts,4,.12)
    parts[i].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        fit(parts,4,.12)


def test_stock():
    p = [m for _,m in ladder(5,0)]
    assert all(m.is_volume and m.body_count==1 for m in p)
    area = 24*sin(pi/24)
    assert sum(m.volume for m in p[:11])==pytest.approx(2*5.5*.6+17.5-4.6*area*.218**2)
    assert sum(m.volume for m in p[11:])==pytest.approx(area*(2.35*.215**2+.32*.39**2))


def test_contact():
    for h in (3,4,5):
        for a in np.linspace(0,.18,13):
            p = [m for _,m in press(h,a)]
            fit(p,h,a)
            assert .215<.218*cos(pi/48)
            x,y,z = p[14].bounds.mean(0)
            assert (h-y)*cos(a)+x*sin(a)==pytest.approx(.75)
            assert p[15].bounds[1,1]==pytest.approx(y-.25)
            assert p[29].bounds[0,1]>0
    with pytest.raises(ValueError):
        list(ladder(6,0))


def test_palace():
    c = Counter(r for r,_ in builder('sagardotegi')())
    assert c['rung']==36 and c['keeper']==12 and c['lever']==6
    assert c['stave']==1152 and c['post']==78 and c['clay']+c['ochre']+c['rust']==49680
