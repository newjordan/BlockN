from collections import Counter
import numpy as np
import pytest
from core.architecture.akashi_tsuki import race, PITCH
from core.architecture.timber_monuments import builder


def fit(parts):
    for i,m in enumerate(parts):
        x,y,z = m.vertices.T
        angle = (i%48 if i<96 else 4*(i-96))*PITCH
        np.testing.assert_allclose(x*np.sin(angle)+z*np.cos(angle),
                                   np.sign(x*np.sin(angle)+z*np.cos(angle))*np.hypot(x,z)*np.sin(PITCH/2),atol=1e-9)
        assert m.bounds[:,1]==pytest.approx([0,.74] if i<96 else [.25,.88])


@pytest.mark.parametrize('index',[0,1,47,48,49,95,96,97,107])
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in race(0)]
    fit(parts)
    parts[index].apply_translation(.053*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_running_clearance():
    # Inscribed circle of outer wall vs circumscribed shoe; converse on inside.
    parts = list(race(0))
    for y,low,high in [(.25,2.13,2.67),(.88,2.28,2.52)]:
        for role,m in parts[96:]:
            r = np.linalg.norm(m.vertices[m.vertices[:,1]==y][:,[0,2]],axis=1)
            assert low<r.min()*np.cos(PITCH/2) and r.max()<high*np.cos(PITCH/2)
    area = 48*np.sin(PITCH)/2
    for side in range(2):
        a,b = [(1.94,2.4),(2.4,2.86)][side]
        vol = sum(m.volume for _,m in parts[48*side:48*side+48])
        for r,h in [(.27,.28),(.12,.21)]:
            c,d = [(2.4-r,2.4),(2.4,2.4+r)][side]
            vol += area*(d*d-c*c)*h
        assert vol==pytest.approx(area*(b*b-a*a)*.74)


def test_palace():
    c = Counter(role for role,_ in builder('akashi_tsuki')())
    assert c['star']==63 and c['shoe']==108 and c['curb']==c['heart']==432
    assert c['bridge']==192 and c['kawara']>40000
