from collections import Counter
import numpy as np
import pytest
from core.architecture.zenkoji import landing, passage
from core.architecture.timber_monuments import builder


def seated(parts):
    for key in parts[2:]:
        matches = [np.linalg.norm(key.vertices[:,None]-m.vertices,axis=2).min(1)<1e-8
                   for m in parts[:2]]
        if not all(mask.sum()==8 for mask in matches) or not np.logical_or(*matches).all():
            return False
    return True


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    p = [m for _,m in landing()]
    assert seated(p)
    p[i].apply_translation(.035*d)
    assert not seated(p)


def test_bias():
    p = [m for _,m in landing()]
    assert all(m.is_volume for m in p)
    assert sum(m.volume for m in p)==pytest.approx(4*.32)
    for key in p[2:]:
        for v in key.vertices:
            assert np.any(np.all(np.isclose(key.vertices,v+[0,.32 if v[1]<-.1 else -.32,0]),axis=1))


def test_circuit():
    pieces = list(passage())
    for s in (-1,1):
        steps = [m.bounds for r,m in pieces if r=='step' and s*m.centroid[0]>0]
        np.testing.assert_allclose(np.array(steps)[:,1,1],-.18*np.arange(1,21))
        np.testing.assert_allclose(np.abs(np.array(steps)[:,:,0]).min(1),2+.3*np.arange(20))
        for t in (-1,1):
            leaves = [m.vertices for r,m in pieces if r=='leaf' and s*m.centroid[0]>0 and t*m.centroid[2]>0]
            v = np.vstack(leaves)*[s,1,t]
            np.testing.assert_allclose([v.min(0),v.max(0)],[[8,-3.92,8],[10,-3.6,10]])
    path = [m for r,m in pieces if r=='path']
    assert len(path)==192 and all(np.isclose(m.bounds[1,1],-3.6) for m in path)


def test_monument():
    c = Counter(r for r,_ in builder('zenkoji')())
    assert c['post']==66 and c['hijiki']==198
    assert c['leaf']==c['lock']==8 and c['step']==40
    assert c['kawara']==40*(117+99+94+74)
