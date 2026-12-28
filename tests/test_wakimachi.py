from collections import Counter
from math import cos, sin, pi
import numpy as np
import pytest
from core.architecture.wakimachi import box, shutter
from core.architecture.timber_monuments import builder


def seated(parts):
    jamb,low,high,key,strap,pin = parts
    if not np.allclose(pin.bounds,[[-.08,-.36,-.08],[.08,.36,.08]]):
        return False
    for m,y in zip((low,high,strap),(-.22,.22,0)):
        if not np.isclose(np.linalg.norm(m.vertices[:,::2],axis=1),.082).sum()==64:
            return False
        if abs(m.centroid[1]-y)>1e-7:
            return False
    for z in (-.82,-.38):
        for x in (-.16,.16):
            for y in (-.29,-.15,.15,.29,.41+.1*(z+.6)):
                if min(np.linalg.norm(jamb.vertices-[x,y,z],axis=1))>1e-7:
                    return False
    return np.allclose(key.bounds,[[-.16,.29,-.99],[.16,.446,-.24]])


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('i',range(6))
def test_damage(i,axis):
    parts = [m for _,m in box(.5)]
    assert seated(parts)
    parts[i].apply_translation(.02*axis)
    assert not seated(parts)


def test_fold():
    for a in np.linspace(0,1.07,33):
        pieces = list(shutter(a))
        assert all(m.is_volume for _,m in pieces)
        assert seated([m.apply_translation([0,1,0]) for _,m in pieces[:6]])
        elbow = [2*cos(a),2*sin(a)]
        assert pieces[-1][1].centroid==pytest.approx([4*cos(a),0,0])
        for role,m in pieces:
            if role=='knuckle':
                d = np.linalg.norm(m.vertices[:,::2]-elbow,axis=1)
                assert np.isclose(d,.082).sum()==64
            if role=='hinge':
                assert m.centroid[::2]==pytest.approx(elbow)
        assert .08<.082*cos(pi/32)
        jamb,low,high,key = [m for _,m in pieces[:4]]
        assert jamb.volume==pytest.approx(.44*(1.06*.48-.32*(.28+.12)))
        assert key.volume==pytest.approx(.32*.75*(.12-.0015))


def test_street():
    c = Counter(k for k,_ in builder('wakimachi')())
    assert c['pintle']==c['kusabi']==96 and c['renji']==1248
    assert c['kawara']==20544 and c['tread']==225 and c['ai']==60
