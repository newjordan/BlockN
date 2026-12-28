from collections import Counter
import numpy as np
import pytest
from core.architecture.zaan import head, rotor
from core.architecture.timber_monuments import builder


def fits(parts):
    # Sample both sides of every internal cheek, shoulder and exposed pin end.
    probes = []
    for n in (0,1):
        for s in (-1,1):
            for d in (-.02,.02):
                for x,y,z in [(.7+s*.1+d,.23,1),(.7,.23,1+s*.1+d),(.7,s*1.45+d,1),
                              (.16,s*.4+d,1),(.16,.2,1+s*.4+d),(s*18+d,.13,1),
                              (s*1.2+d,.93,1)]:
                    probes.append((-y,x,z+1.4) if n else (x,y,z))
                    probes.append((-y,-x,z+1.4) if n else (-x,y,z))
    p = np.array(probes)
    count = np.zeros(len(p))
    for m in parts:
        r = m.triangles[None]-p[:,None,None,:]
        a,b,c = (r/np.linalg.norm(r,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.array_equal(count,(np.abs(p[:,:2]).max(1)<1.2)|
                          ((np.abs(p[:,:2]).max(1)>10)&(np.abs(p[:,:2]).max(1)<18))|
                          np.isclose(np.abs(p[:,:2]).max(1),1.43))


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(7))
def test_shift(index,axis):
    parts = [m for _,m in head()]
    assert fits(parts)
    parts[index].apply_translation(.05*axis)
    assert not fits(parts)


def test_sweep_and_gangs():
    counts = Counter(r for r,m in builder('zaan')())
    assert counts['blade']==85 and counts['tooth']==2720
    assert counts['whip']==124 and counts['linen']==4 and counts['peg']==4
    for angle in np.linspace(0,2*np.pi,33):
        for role,m in rotor(angle):
            if role!='head':
                assert m.bounds[0,1]>11.5 and m.bounds[1,2]<-7.6
