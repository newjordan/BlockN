from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.ryobu import crossing
from core.architecture.timber_monuments import builder


def inside(mesh, points):
    # Signed solid angle, avoiding a spatial-index dependency.
    r = mesh.triangles[None] - points[:,None,None,:]
    a,b,c = (r/np.linalg.norm(r,axis=-1,keepdims=True)).transpose(2,0,1,3)
    num = (np.cross(a,b)*c).sum(-1)
    den = 1+(a*b+b*c+c*a).sum(-1)
    return abs(np.arctan2(num,den).sum(1))>np.pi


def packed(parts):
    # Sample both sides of every cheek, lap shoulder, bed and sloped wedge seam.
    points = np.array([(x-7,y,z) for x,z in product((-.62,-.32,-.28,.28,.32,.62),repeat=2)
                       for y in (9.98,10.02,10.48,10.52,10.98,11.02,11.246+.13*x,
                                 11.254+.13*x,11.48,11.52)])
    return np.all(sum(inside(m,points) for m in parts)==1)


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('part',range(5))
def test_damage(part,axis):
    parts = [m for _,m in crossing()][:5]
    assert packed(parts)
    parts[part].apply_translation(.06*axis)
    assert not packed(parts)


def test_procession():
    counts = Counter(r for r,m in builder('ryobu')())
    assert counts['oya']==counts['sashi']==10
    assert counts['hikae']==counts['kusabi']==20
    assert counts['silk']==100 and counts['float']==150
    assert counts['kawara']==7200 and counts['nuki']==5
