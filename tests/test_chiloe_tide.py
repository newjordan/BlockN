from collections import Counter
from math import sin, cos
import numpy as np
import pytest
from core.architecture.chiloe_tide import scarf, STEP
from core.architecture.timber_monuments import builder


def seated(parts):
    for i,m in enumerate(parts):
        for z in ((-.56,.56) if i==2 else (-.35,.35)):
            for r in ([5.18,5.4,5.62] if i==2 else [5.18,5.4,5.62][i:i+2]):
                for s in (-1,1):
                    point = [s*r*sin(.026)+max(s,0)*.1*z,12+r*cos(.026),z]
                    if min(np.linalg.norm(m.vertices-point,axis=1))>1e-7:
                        return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('i',range(3))
def test_damage(i,axis):
    parts = [m for _,m in scarf()]
    assert seated(parts)
    parts[i].apply_translation(.02*axis)
    assert not seated(parts)


def test_scarf():
    a,b,key = [m for _,m in scarf()]
    assert all(m.is_volume for m in (a,b,key))
    area = .5*(5.8**2-5**2)*(4*sin(STEP)+sin(STEP-.026)+sin(.052)
            +cos(.026)*(sin(.05)-sin(.026))+sin(STEP)*cos(.026)-cos(STEP)*sin(.05))
    assert a.volume+b.volume+key.volume*.7/1.12==pytest.approx(.7*area)
    # At each overlapping section the moving wide flank retreats by stroke/10.
    for stroke in np.linspace(0,.9,37):
        for z in np.linspace(max(-.35,stroke-.56),.35,5):
            for r in (5.18,5.4,5.62):
                face = key.vertices[np.isclose(key.vertices[:,1],12+r*cos(.026)) & (key.vertices[:,0]>0)]
                lo,hi = sorted(face,key=lambda p:p[2])
                x = np.interp(z-stroke,[lo[2],hi[2]],[lo[0],hi[0]])
                assert r*sin(.026)+.1*z-x==pytest.approx(.1*stroke)


def test_harbour():
    c = Counter(k for k,_ in builder('chiloe_tide')())
    assert c['draw']==c['futtock']==c['crown']==23
    assert c['lining']==608 and c['seat']==152 and c['rib']==598
    assert c['slate']+c['blue']==10080+8*27 and c['louvre']==360
