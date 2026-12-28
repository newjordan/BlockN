from collections import Counter
from itertools import product
from math import cos, sin, pi
import numpy as np
import pytest
from core.architecture.bergen import trunnions
from core.architecture.timber_monuments import builder


def fitted(parts,a):
    for prefix,z in [('near',-.62),('far',.62)]:
        for end,(r,y),s in product((z-.28,z+.28),[(.231,-.94),(.14,-.64)],(-1,1)):
            for name in ('foot','shoe'):
                if not np.any(np.all(np.isclose(parts[prefix+name].vertices,[r*s,y,end]),axis=1)):
                    return False
        if not np.allclose(parts[prefix+'ring'].bounds,[[-.32,-.32,z-.28],[.32,.32,z+.28]]):
            return False
    if not np.allclose(parts['spindle'].bounds,[[-.118,-.118,-1.1],[.118,.118,1.1]]):
        return False
    for role,r in [('hub',0),('jib',4.16)]:
        if not np.allclose(parts[role].center_mass,[-r*cos(a),r*sin(a),0]):
            return False
    return True


@pytest.mark.parametrize('role',[role for role,m in trunnions(0)])
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(role,shift):
    parts = dict(trunnions(.6))
    assert fitted(parts,.6)
    parts[role].apply_translation(shift)
    assert not fitted(parts,.6)


def test_fold():
    for a in np.linspace(0,pi/2,37):
        parts = dict(trunnions(a))
        assert fitted(parts,a)
        # Shaft circumradius below polygonal bore apothem even between indexing angles.
        for name in ('nearring','farring','hub'):
            radii = np.linalg.norm(parts[name].vertices[:,:2],axis=1)
            assert radii.min()*cos(pi/24)>.118
        for name in ('jib','hub'):
            assert np.abs(parts[name].vertices[:,2]).max()<.34
    assert all(m.is_volume for m in parts.values())
    for side in ('near','far'):
        assert np.isclose(sum(parts[side+k].volume for k in ('foot','shoe')), .84*.88*.56)
    parts['nearshoe'].apply_transform([[1,0,0,0],[0,-1,0,-1.26],[0,0,-1,-1.24],[0,0,0,1]])
    assert not fitted(parts,a)


def test_exchange():
    counts = Counter(role for role,m in builder('bergen')())
    assert counts['jib']==counts['nearshoe']==counts['farshoe']==9
    assert counts['wallplate']==81 and counts['pile']==495
    assert counts['rack']==72*52 and counts['kawara']==14112
