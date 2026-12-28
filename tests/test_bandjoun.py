from collections import Counter
import numpy as np
import pytest
from core.architecture.bandjoun import frame, K, RINGS
from core.architecture.timber_monuments import builder


def fits(parts):
    for i in (1,3,5):
        key = parts[i+1].vertices
        for member in (parts[0],parts[i]):
            dist = np.linalg.norm(key[:,None]-member.vertices,axis=2)
            if (dist.min(axis=1)<1e-7).sum()!=8:
                return False
    return True


def test_crossings():
    p = [m for _,m in frame()]
    assert fits(p) and all(m.is_volume for m in p)
    blank = .34*.6*13+sum(2*K*r*.6*.6-.34*.6*.6 for r in RINGS)
    assert sum(m.volume for m in p)==pytest.approx(blank+3*.28*.14*.18)
    for key in p[2::2]:
        x,y,z = key.vertices.T
        depth = y-34-1.5*z
        for stroke in np.linspace(0,.75,51):
            assert np.all(abs(x)<=.07*(1+.45*(depth+stroke))+1e-9)


@pytest.mark.parametrize('i',range(7))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    p = [m for _,m in frame()]
    assert fits(p)
    p[i].apply_translation(.04*d)
    assert not fits(p)


def test_house():
    c = Counter(r for r,_ in builder('bandjoun')())
    assert c['ring']==c['drift']==96 and c['spar']==32
    assert c['ebony']==148+4*36
    assert c['reed']+c['rush']+c['straw']==32*(60*9+5+22*9)


def test_square_eave():
    from core.architecture.bandjoun import STEP, skirt, rotation_matrix
    for i in range(32):
        angle = STEP*(i+.5)
        rot = rotation_matrix(angle,[0,1,0])
        for role,m in list(skirt(angle))[22::23]:
            x,y,z = m.apply_transform(rot).vertices.T
            np.testing.assert_allclose(np.maximum(abs(x),abs(z))[y<7.81],20)
