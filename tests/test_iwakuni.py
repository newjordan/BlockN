import numpy as np
from core.architecture.iwakuni import bundle, members


def locked(pair):
    if len(pair)!=2:
        return False
    a,b = [m.vertices for m in pair]
    shared = [v for v in a if np.any(np.all(np.isclose(b,v),axis=1))]
    return len(shared)==12 and np.isclose(np.ptp(np.array(shared)[:,0]),1)


def test_hook():
    beams = [m for _,m in bundle(4.6) if m.centroid[2]<-1.9]
    assert all(m.is_volume for m in beams)
    assert locked(beams[:2]) and not locked(beams[:1])
    beams[1].apply_translation([.02,0,0])
    assert not locked(beams[:2])


def test_wrapped():
    parts = [(r,m) for r,m in members() if r in ('hook','heel','strap')]
    joints = set()
    for r,m in parts:
        if r!='strap':
            for i,u in enumerate(m.bounds[:,0]):
                if abs(u)%1.5:
                    joints.add((u+.5-i,round(m.centroid[2])))
    bands = [(round(m.centroid[0],2),round(m.centroid[2])) for r,m in parts if r=='strap']
    def complete(stock):
        return all(stock.count(j)==2 for j in joints)
    assert len(joints)==300 and complete(bands)
    assert not complete(bands[1:])


def test_crossing():
    parts = [(r,m) for r,m in members() if r in ('landing','deck','panel','counter')]
    walk = sorted((m.bounds for r,m in parts if r in ('deck','landing')),key=lambda b:b[0,0])
    assert walk[0][0,0]==-116 and walk[-1][1,0]==116
    assert all(a[1,0]==b[0,0] for a,b in zip(walk,walk[1:]))
    def clear():
        return all(abs(m.centroid[2])-m.extents[2]/2>2 for r,m in parts if r in ('panel','counter'))
    assert clear()
    counter = next(m for r,m in parts if r=='counter')
    counter.apply_translation([0,0,-counter.centroid[2]])
    assert not clear()
