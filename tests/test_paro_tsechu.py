from collections import Counter
import numpy as np
import pytest
from core.architecture.paro_tsechu import fan
from core.architecture.timber_monuments import builder


def fit(parts):
    left,a,b,right,c,d,cap,bolt,tusk = parts
    for i,m in enumerate((left,right,cap)):
        for x in (-.14,.14):
            for z in (-.14,.14):
                for y in (i*.5,i*.5+.5):
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for m,p,q in ((left,a,b),(right,c,d)):
        slope = np.ptp(m.vertices[:,0])-.64
        slope *= (1 if m is left else -1)/9
        for pad,w in ((p,-4.65),(q,3.65)):
            np.testing.assert_allclose(pad.centroid[[0,2]],[w*slope,w])
            np.testing.assert_allclose(pad.bounds[:,1],[m.bounds[1,1],cap.bounds[1,1]])
    for x in (-.14,.14):
        for y in (-.23,0):
            for z in (-.07,.07):
                assert np.linalg.norm(bolt.vertices-[x,y,z],axis=1).min()<1e-8
                if x>0:
                    assert np.linalg.norm(tusk.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('index',range(9))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in fan()]
    fit(parts)
    parts[index].apply_translation(.041*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_recovered_stock():
    for role,m in fan():
        if role in ('leftwing','rightwing','spine'):
            x,_,z = m.vertices.T
            slope = {"leftwing":.29,"rightwing":-.29,"spine":0}[role]
            assert np.max(abs(x-slope*z))<.320001
            assert m.volume==pytest.approx((9*.64-.28**2)*.5)
        if role=='bolt':
            assert m.volume==pytest.approx(.28**2*1.92+.56**2*.22-.28*.23*.14)


def test_festival():
    c = Counter(r for r,_ in builder('paro_tsechu')())
    assert c['bolt']==c['tusk']==35 and c['packer']==140
    assert c['mat']==1440 and c['shake']==5*(4*56*13+4*40*16)
