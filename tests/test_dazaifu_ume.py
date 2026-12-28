from collections import Counter
from math import sin, cos
import numpy as np
import pytest
from core.architecture.dazaifu_ume import blade, radial, TURN
from core.architecture.timber_monuments import builder


def seat(meshes):
    for i,m in enumerate(meshes):
        n = meshes[(i+1)%5]
        # Intersect both pairs of flank planes independently in world coordinates.
        normals = [[sin(a*TURN),cos(a*TURN)] for a in (i,i+1)]
        for u in (5.6,6.4):
            for v in (5.6,6.4):
                x,z = np.linalg.solve(normals,[u,v])
                for part in (m,n):
                    assert np.linalg.norm(part.vertices-[x,11.5,z],axis=1).min()<1e-8


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    meshes = [m for _,m in radial(blade,5)]
    seat(meshes)
    meshes[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        seat(meshes)


def test_laps():
    for _,m in radial(blade,5):
        assert m.is_volume and m.body_count==1
        assert m.volume==pytest.approx(13.5*.8-.8**2/sin(TURN))


def test_court():
    c = Counter(r for r,_ in builder('dazaifu_ume')())
    assert c['blade']==25 and c['paper']==700
    assert c['kawara']>=40600 and c['taruki']>=3000
    assert c['shinbashira']>=1
