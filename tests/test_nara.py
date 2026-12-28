import numpy as np
from core.architecture.nara import socket, lotus, members


def fits(parts):
    keys = [m for r,m in parts if r=='drive']
    if len(keys)!=2:
        return False
    lower,upper = keys
    spoke = dict(parts)['spoke']
    crown = dict(parts)['crown']
    return (np.allclose(lower.vertices[[2,3,6,7]],upper.vertices[[0,1,4,5]])
            and np.isclose(lower.bounds[0,1],spoke.bounds[1,1])
            and np.isclose(upper.bounds[1,1],crown.bounds[0,1])
            and np.allclose(lower.bounds[:,0],spoke.bounds[:,0])
            and lower.bounds[0,2]<crown.bounds[0,2]<crown.bounds[1,2]<lower.bounds[1,2])


def test_opposed_drives():
    p = list(socket())
    assert all(m.is_volume for _,m in p)
    assert fits(p) and not fits(p[:-1])
    p[-1][1].apply_translation([0,0,.12])
    assert not fits(p)


def slides(p):
    tail = dict(p)['tail']
    sides = [m for r,m in p if r=='groove']
    return (len(sides)==2 and tail.vertices[4,0]>tail.vertices[6,0]
            and np.isclose(tail.bounds[1,2],dict(p)['stop'].bounds[0,2])
            and np.allclose(sides[0].vertices[4:],tail.vertices[:4])
            and np.allclose(sides[1].vertices[:4],tail.vertices[4:]))


def test_dovetail():
    p = list(lotus())
    assert slides(p) and not slides(p[:2]+p[3:])
    dict(p)['tail'].apply_translation([.08,0,0])
    assert not slides(p)


def supported(d):
    for r,s in [('hanger','binder'),('binder','beam')]:
        for a,b in d[r]:
            if not any(np.isclose(b[1],c[1]) and all(min(b[i],e[i])>max(a[i],c[i])
                       for i in (0,2)) for c,e in d[s]):
                return False
    return True


def test_hall():
    d = {}
    for role,m in members():
        if role in ('hanger','binder','beam','spoke','tail','petal'):
            d.setdefault(role,[]).append(m.bounds.copy())
    assert len(d['spoke'])==len(d['tail'])==32 and len(d['petal'])==128
    assert len(d['hanger'])==4 and supported(d)
    d['binder'][1][:,1] -= .2
    assert not supported(d)
