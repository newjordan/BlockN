from collections import Counter, defaultdict
import numpy as np
import pytest
import trimesh
from core.architecture.zaan_gilde import gate, slipper
from core.architecture.timber_monuments import builder


def fit(parts):
    oak,*gibs = parts
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert np.allclose(oak.bounds,[[2,-.5,-.62],[3,.5,.62]])
    for s,gib in zip((-1,1),gibs):
        assert np.allclose(gib.bounds.mean(0)[:2],[2.5,0])
        for x in (2.25,2.75):
            for y in (-.5,.5):
                v = [x,y,.4*s+.14*y]
                assert np.linalg.norm(oak.vertices-v,axis=1).min()<1e-8
                assert max(trimesh.proximity.closest_point_naive(gib,[v,[x,y,.25*s]])[1])<1e-8
    assert oak.volume+sum(g.volume/1.44 for g in gibs)+.25==pytest.approx(1.24)


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in slipper()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_full_turn():
    heights = []
    for angle in np.linspace(0,2*np.pi,73):
        group = defaultdict(list)
        for role,m in gate(angle):
            if role=='blade':
                break
            group[role].append(m)
        a,b = [m.center_mass for m in group['pin']]
        assert np.linalg.norm(a-b)==pytest.approx(5)
        assert np.linalg.norm(b-[0,15,0])==pytest.approx(1)
        assert abs(a[0])<1e-9
        heights.append(a[1])
        for pin,eye in zip((a,b),group['eye']):
            assert np.allclose(pin,eye.center_mass)
            assert np.linalg.norm(eye.vertices[:,:2]-pin[:2],axis=1).min()==pytest.approx(.16)
        for i,m in enumerate(group['slipper']):
            rail = group['race'][i//2]
            assert np.allclose(m.bounds.mean(0),[rail.centroid[0],a[1]-6*(i%2),0])
            assert rail.bounds[0,1]<m.bounds[0,1]<m.bounds[1,1]<rail.bounds[1,1]
    assert np.allclose([min(heights),max(heights)],[9,11])


def test_palace():
    c = Counter(r for r,_ in builder('zaan_gilde')())
    assert c['link']==25 and c['blade']==375 and c['tooth']==9750
    assert c['slipper']==100 and c['gib']==200 and c['kusabi']==220
    assert c['kawara']==36000 and c['spire']==10
