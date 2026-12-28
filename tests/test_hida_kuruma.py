from collections import Counter
import numpy as np
import pytest
from core.architecture.hida_kuruma import bridge, LIMIT, LANDING, RADIUS
from core.architecture.timber_monuments import builder


def audit(parts,a):
    d = np.array([0,6*np.cos(a),6*np.sin(a)])
    for i,z in enumerate((4,7)):
        for j in range(2):
            base = np.array([0,4,z])+j*d
            for mesh,x in zip(parts[11*i+5*j:11*i+5*j+5],[2,2.64,2.3,1.64,2.96]):
                assert mesh.is_volume
                assert np.allclose(mesh.bounds.mean(0),base+[x,0,0])
            for eye in parts[11*i+5*j:11*i+5*j+2]:
                assert min(np.linalg.norm(eye.vertices[:,1:]-base[1:],axis=1))*np.cos(np.pi/32)>.2
        link = parts[i*11+10]
        for k in range(2):
            end = link.vertices[[0,1,4,5] if not k else [2,3,6,7]].mean(0)
            assert np.allclose(end,[2.64,4,z]+(.06+.88*k)*d)
    assert 3*np.cos(a)>.36*np.sqrt(2)+.23


def sample(a):
    return [m for r,m in bridge(a)][33:55]


@pytest.mark.parametrize('index',range(22))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = sample(.8)
    audit(parts,.8)
    parts[index].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        audit(parts,.8)


def test_stroke():
    for a in np.linspace(0,LIMIT,51):
        audit(sample(a),a)
        deck = [m.bounds[1] for r,m in bridge(a) if r=='plank']
        assert np.allclose(np.array(deck)[:,1],4.56+6*np.cos(a))
    assert deck[-1][1:]==pytest.approx([LANDING,34-RADIUS])


def test_procession():
    counts = Counter()
    for role,m in builder('hida_kuruma')():
        counts[role]+=1
        if role=='stage':
            v = m.vertices
            assert (np.isclose(v[:,2],-RADIUS)&np.isclose(v[:,1],LANDING)).sum()==2
    assert counts['finial']==9 and counts['link']==counts['rim']==36
    assert counts['pin']==72 and counts['lantern']==576
    assert counts['hashira']==576 and counts['kusabi']==720
    assert counts['kawara']>30000
