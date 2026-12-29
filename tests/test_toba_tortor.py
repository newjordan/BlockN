from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.toba_tortor import cradle, panel, crest
from core.architecture.timber_monuments import builder


def fit(parts,w):
    head,comb,*ties = parts
    def corner(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9
    for s,t in product((-1,1),repeat=2):
        for m in (head,comb):
            for y in (-.4,):
                corner(m,s*.5,y,t*.6)
        for tie,a in zip(ties,(-.4,.24)):
            for x in (.5,.5+w):
                corner(head,s*x,0,a)
                for m in (head,tie):
                    corner(m,s*x,-1,a+.08+t*.08)
            corner(tie,s*.5,.6,a+.08+t*.08)


@pytest.mark.parametrize('w',[.05,.08,.12])
def test_wrap(w):
    parts = [m for _,m in cradle(w)]
    fit(parts,w)
    assert [m.euler_number for m in parts]==[-6,2,0,0]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4.8+2.8-.8*1.2+.32*((1+2*w)*(1.6+2*w)-1.6-2*w))


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in cradle()]
    parts[i].apply_translation(.11*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.08)


def test_saddle():
    for z in range(24,49,4):
        assert crest(z-1)==crest(z)==crest(z+1)
    for i in range(51):
        z = 23+i/2
        for j in range(18):
            a,b = (.65+8.35*k/18 for k in (j,j+1))
            m,n = panel(a,b,z,z+.5),panel(a,b,z+.5,z+1)
            assert m.is_volume
            np.testing.assert_allclose(m.vertices[1::2],n.vertices[::2])


def test_village():
    c = Counter(role for role,m in builder('toba_tortor')())
    assert c['rattan']==c['trestle']==112 and c['head']==56
    assert c['seat']+c['bench']==1440 and c['tread']==144
    assert c['reed']+c['thatch']==13824
