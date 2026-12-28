from collections import Counter
import numpy as np
import pytest
from core.architecture import huanghe as hh
from core.architecture.timber_monuments import builder


def seated(parts,r):
    # Remove rake and check the three keyways against the cross-key's underside.
    def local(m):
        x,y,z = m.vertices.T
        u = x-(r-1)/hh.C
        return np.column_stack((u,y-9.25-.4*hh.C*u,z))
    arm,left,right,key,lid,sole,post = map(local,parts)
    def limits(p):
        return [p.min(0),p.max(0)]
    if not np.allclose(limits(key),[[-.13,-.24,-.59],[.13,0,.59]]):
        return False
    for p,z in [(left,-.36),(arm,-.18),(right,.18)]:
        for x in (-.13,.13):
            for h in (-.24,0):
                edge = p[np.isclose(p[:,0],x)&np.isclose(p[:,1],h),2]
                if len(edge)!=2 or not np.allclose(sorted(edge),[z,z+(.36 if p is arm else .18)]):
                    return False
    return (np.allclose(limits(lid),[[-.6,0,-.36],[.6,.16,.36]]) and
            np.allclose(limits(sole),[[-.6,-.78,-.36],[.6,-.56,.36]]) and
            np.allclose(limits(post[post[:,1]>-1]),[[-.31,-.78,-.31],[.31,-.78,.31]]))


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('piece',range(7))
def test_damage(piece,axis):
    for r in range(11,16):
        parts = [m for _,m in hh.corner(r)]
        assert seated(parts,r)
        parts[piece].apply_translation(axis*.05)
        assert not seated(parts,r)


def test_tower():
    counts = Counter(role for role,_ in builder('huanghe')())
    assert counts['dragon']==counts['spline']==40
    assert counts['ang']==counts['gong']==counts['dou']==480
    assert counts['rib']==12800 and counts['joist']==320
