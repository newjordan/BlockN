from collections import Counter
import numpy as np
import pytest
from core.architecture.aveiro import davit, vault
from core.architecture.timber_monuments import builder


def seated(parts):
    for i,(m,z,d) in enumerate(zip(parts,[-.55,-.55,-.815,.55,.55,.815,0,0],
                                   [.4,.4,.13,.4,.4,.13,1.5,.66])):
        if not np.allclose(m.bounds[:,2],[z-d/2,z+d/2]):
            return False
        if i in (1,4):
            if not np.allclose(m.bounds[:,:2],[[-.5,-5],[.5,-.5]]):
                return False
        else:
            r = np.linalg.norm(m.vertices[:,:2],axis=1)
            if not np.allclose(m.centroid[:2],0) or not np.isclose(
                    r.max() if i in (2,5,6) else r.min(),
                    [.16,0,.26,.16,0,.26,.16,.18][i]):
                return False
    return True


@pytest.mark.parametrize('i',range(8))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(i,delta):
    parts = [m for _,m in davit(.5)]
    assert seated(parts)
    parts[i].apply_translation(delta)
    assert not seated(parts)


def test_arc():
    for angle in np.linspace(0,np.pi/3,65):
        p = [m for _,m in davit(angle)]
        assert seated(p)
        assert p[0].volume/.4+p[6].volume/1.5 == pytest.approx(1)
        assert .18*np.cos(np.pi/16)>.16
        assert p[8].bounds[0,2]>p[0].bounds[1,2]
        assert p[8].bounds[1,2]<p[3].bounds[0,2]
        assert np.dot(p[8].vertices[:,:2],[np.cos(angle),np.sin(angle)]).min()==pytest.approx(.5)


def test_shell():
    for i in range(-24,23):
        a,b = [vault(k,0,1,0,.6) for k in (i,i+1)]
        assert a.vertices[4:]==pytest.approx(b.vertices[:4])
    counts = Counter()
    for r,m in builder('aveiro')():
        counts[r] += 1
        if r=='kawara':
            assert abs(m.vertices[:,2]).max() <= 33.000001
    assert counts['rib']==816 and counts['jaw']==36 and counts['boom']==18
    assert counts['kawara']==19200 and counts['fold']==64
