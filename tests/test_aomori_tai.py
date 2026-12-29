from collections import Counter
import numpy as np
import pytest
from core.architecture.aomori_tai import members, cradle, step
from core.architecture.timber_monuments import builder


def fit(p):
    key = p[9]
    assert np.allclose(key.bounds,[[-.16,1.37,-1.56],[.16,1.66+.052*1.56,1.56]])
    for i,lo,hi in [(2,-1.18,-.64),(5,.64,1.18),(8,-.31,.31)]:
        for x,y,z in key.vertices:
            d = lo if z<0 else hi
            h = y if y<1.4 else y+.052*(d-z)
            assert np.linalg.norm(p[i].vertices-[x,h,d],axis=1).min()<1e-8
    assert np.allclose(p[6].bounds,[[-.15,-.15,-.64],[.15,.15,.64]])
    for i,z in [(0,-.48),(3,.48),(7,0)]:
        v = p[i].vertices
        assert np.isclose(v[:,2].mean(),z)
        assert np.isclose(np.linalg.norm(v[:,:2],axis=1),.157).sum()==64
        if i!=7:
            assert np.allclose(p[i+1].bounds,[[-.4,-2,z-.16],[.4,-.85,z+.16]])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(10))
def test_damage(axis,part):
    p = [m for _,m in step(0)]
    fit(p)
    p[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(p)


def test_fold():
    for a in np.linspace(0,np.pi/5,37):
        p = [m for _,m in step(a)]
        assert len(p)==9+(a==0)
        assert p[8].bounds[0,1]>.4
        for v in p[8].vertices:
            if np.isclose(np.linalg.norm(v[:2]),np.hypot(.4,.85)):
                assert np.linalg.norm(p[7].vertices-v,axis=1).min()<1e-8
    p = [m for _,m in step(0)]
    p[9].vertices[p[9].vertices[:,1]>1.4,1]=1.66
    with pytest.raises(AssertionError):
        fit(p)


def test_laps_and_fleet():
    stock = [m for r,m in cradle() if r!='float']
    assert sum(m.volume for m in stock)==pytest.approx(.8*(52*5+17*.8*20-85*.8))
    for runner in stock[:5]:
        for beam in stock[5:]:
            for x in beam.bounds[:,0]:
                for z in runner.bounds[:,2]:
                    for m in (beam,runner):
                        assert np.linalg.norm(m.vertices-[x,-.92,z],axis=1).min()<1e-8
    assert builder('aomori_tai') is members
    c = Counter(r for r,m in members())
    assert c['runner']==30 and c['baulk']==102 and c['float']==9360
    assert c['pivot']==6 and c['lock']==3 and c['bamboo']==5760
