from collections import Counter
import numpy as np
import pytest
from core.architecture.taketa_akari import members, joint, turn
from core.architecture.timber_monuments import builder


def fit(lower,upper,spoke,key):
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for rim,y in ((lower,.35),(upper,.85)):
        for x in (5.6,6.4):
            for z in (-.24,.24):
                corner(rim,[x,y,z])
                corner(spoke,[x,y,z])
        for z in (-.11,.11):
            for x in (6.4,6.66+.2*(y-.6)):
                corner(spoke,[x,y,z])
                ends = key.vertices[np.isclose(key.vertices[:,2],z)]
                ends = ends[(ends[:,0]>6.5)==(x>6.5)]
                assert len(ends)==2
                a,b = sorted(ends,key=lambda v:v[1])
                assert a[1]<y<b[1]
                assert a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1])==pytest.approx(x)


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    stock = [m for _,m in joint()]
    fit(*stock)
    stock[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(*stock)


def test_closure_and_stock():
    lo,hi,beam,key = [m for _,m in joint()]
    assert lo.volume+hi.volume+.8*.48*.5==pytest.approx(.8*12*np.tan(np.pi/12)*1.2)
    assert beam.volume+.26*.22*.5==pytest.approx(3.6*.84*.8+1.5*.48*.5)
    for rim in (lo,hi):
        ring = [turn(rim.copy(),i).vertices for i in range(12)]
        for a,b in zip(ring,ring[1:]+ring[:1]):
            assert (np.linalg.norm(a[:,None]-b,axis=2)<1e-8).sum()==6
    key.vertices[key.vertices[:,0]>6.5,0]=6.66
    with pytest.raises(AssertionError):
        fit(lo,hi,beam,key)


def test_citadel():
    assert builder('taketa_akari') is members
    counts = Counter(r for r,m in members())
    assert counts['shinbashira']==9 and counts['hashira']==936
    assert counts['upper']==counts['lower']==counts['tusk']==counts['spoke']==468
    assert counts['kawara']==22464 and counts['hood']==6480
    assert counts['take']+counts['bamboo']==12*(24*57+15*65)
