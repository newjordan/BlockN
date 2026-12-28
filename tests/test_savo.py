from collections import Counter
from math import pi
import numpy as np
import pytest
import trimesh
from core.architecture.savo import gate
from core.architecture.timber_monuments import builder


def inspect(stock,a):
    rot = trimesh.transformations.rotation_matrix(a,[1,0,0])
    shaft,left,p,right,q = [m.copy().apply_transform(rot) for m in stock]
    assert np.allclose(shaft.bounds,[[-2.55,-.4,-.4],[2.55,.4,.4]])
    for x,m,k in [(-1.5,left,p),(1.5,right,q)]:
        assert np.allclose(m.bounds,[[x-.29,-2.8,-.15],[x+.29,.58,.15]])
        assert np.allclose(k.bounds,[[x-.06,-.06,-.56],[x+.06,.06,.56]])
        for piece in [shaft,m]:
            for u in k.bounds[:,0]:
                for y in k.bounds[:,1]:
                    for z in [-.15,.15]:
                        assert np.linalg.norm(piece.vertices-[u,y,z],axis=1).min()<1e-8
    assert sum(m.volume for m in stock)==pytest.approx(5.1*.8**2+2*(2.58*.58*.3+.32*.12**2))


@pytest.mark.parametrize('a',[0,.86,pi/2])
@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(a,i,axis):
    parts = [m for r,m in gate(a) if r in ('shaft','stile','pin')]
    inspect(parts,a)
    parts[i].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        inspect(parts,a)


def test_sweep():
    for a in np.linspace(0,pi/2,51):
        for role,m in gate(a):
            if role in ('slat','stile'):
                x,y,z = m.vertices.T
                assert abs(x).max()<2.4
                assert (y+.1*z>-2.9).all()
            if role=='journal':
                assert np.allclose(np.linalg.norm(m.vertices[:,1:],axis=1).max(),.25)
    with pytest.raises(ValueError): list(gate(-.01))


def test_palace():
    c = Counter(r for r,_ in builder('savo')())
    assert c['pin']==c['stile']==10 and c['shaft']==5
    assert c['pine']==50 and c['hashira']==90 and c['kusabi']==180
    assert c['shake']==18000 and c['rib']==9000 and c['kawara']==8000
