from collections import Counter
import numpy as np
import pytest
from core.architecture.kanazawa_haku import members, pivot, screen
from core.architecture.timber_monuments import builder


def fit(parts,a):
    for m,ends in zip(parts, [.62,.1,.91]):
        for x in (-ends,ends):
            for z in (-.1,.1):
                for y in (.32,.55+.1*x):
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    assert np.allclose(parts[3].bounds,[[-.15,1,-.15],[.15,14.5,.15]])
    assert np.allclose(parts[4].bounds,[[-.31,14.5,-.31],[.31,14.65,.31]])
    for i,m in enumerate(parts[5:]):
        y = [1,7.25,13.5][i//4]+(i%4)*.25
        assert np.allclose(m.bounds[:,1],[y,y+.25])
        v = m.vertices[:,::2]
        assert np.isclose(np.linalg.norm(v,axis=1),.157).sum()==64
        axis = np.array([(-1)**i*np.cos(a),np.sin(a)])
        assert (v@axis).max()==pytest.approx(.85)


@pytest.mark.parametrize('part',range(17))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    p = [m for _,m in pivot(-.4,.4)]
    fit(p,.4)
    p[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(p,.4)


def test_fold():
    for a in np.linspace(0,np.pi/3,37):
        p = [m for _,m in pivot(-a,a)]
        fit(p,a)
        assert sum(m.volume for m in p[:3])==pytest.approx(1.24*1.48+.58*.23*.2)
        assert all(m.is_volume for m in p)
    p[2].vertices[p[2].vertices[:,1]>.4,1]=.55
    with pytest.raises(AssertionError):
        fit(p,a)
    for a in (0,.36,.96,np.pi/3):
        points = np.array([m.centroid[[0,2]] for role,m in screen(a) if role=='journal'])
        assert np.allclose(np.linalg.norm(np.diff(points,axis=0),axis=1),5)
        assert np.ptp(points[:,0])==pytest.approx(40*np.cos(a))


def test_court():
    assert builder('kanazawa_haku') is members
    c = Counter(r for r,m in members())
    assert c['journal']==54 and c['east']==c['west']==288
    assert c['paper']==48 and c['prop']>=108 and c['kawara']>=34560
