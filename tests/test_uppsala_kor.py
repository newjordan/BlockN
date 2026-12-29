from collections import Counter
import numpy as np
import pytest
from core.architecture.uppsala_kor import chest, members
from core.architecture.timber_monuments import builder


def fit(p,t,d):
    lift = .24*t
    assert np.allclose(p[5].bounds,[[-1.32,1.24+lift,-1],[1.32,1.38+lift,1]])
    for i,x in [(1,-.8),(3,.8)]:
        for edge in [x-.2,x+.2]:
            for z in (-2,2):
                assert np.linalg.norm(p[0].vertices-[edge,.2,z],axis=1).min()<1e-8
            for j,ends in [(i,(-2+t,1.2+t)),(i+1,(-1,1))]:
                for z in ends:
                    assert np.linalg.norm(p[j].vertices-[edge,.72+lift-.24*z,z],axis=1).min()<1e-8
        assert np.isclose(p[i+1].bounds[1,1],p[5].bounds[0,1])
    for m,y,a in zip(p[30:33],[2.3,2.5,2.6],[0,d,0]):
        for x in (-1,0,1):
            for u in (-.14,.14):
                for v in (-.14,.14):
                    assert np.linalg.norm(m.vertices-[x+u,y,v+a],axis=1).min()<1e-8


@pytest.mark.parametrize('part',[0,1,2,3,4,5,30,31,32])
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    p = [m for _,m in chest(.4,0)]
    fit(p,.4,0)
    p[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(p,.4,0)


def test_stroke():
    for t in np.linspace(0,.8,41):
        p = [m for _,m in chest(t,t/2)]
        fit(p,t,t/2)
        for j in range(6,30):
            m = p[j]
            assert m.is_volume
            if j<26:
                for v in m.vertices[m.vertices[:,1]==m.bounds[1,1]]:
                    assert np.linalg.norm(p[j+4].vertices-v,axis=1).min()<1e-8
        assert p[31].volume==pytest.approx(.1*(2.92*2-3*.28**2))
    p[1].vertices[p[1].vertices[:,1]>.3,1]=.72
    with pytest.raises(AssertionError):
        fit(p,.8,.4)


def test_palace():
    assert builder('uppsala_kor') is members
    c = Counter(r for r,m in members())
    assert c['stop']==140 and c['wedge']==280 and c['leather']==3360
    assert c['silver']==420 and c['riser']==840 and c['slate']+c['snow']==30720
