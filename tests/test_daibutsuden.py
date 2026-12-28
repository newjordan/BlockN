import numpy as np
from core.architecture.daibutsuden import mast, members, block


def stock(parts):
    d = {}
    for role,m in parts:
        d.setdefault(role,[]).append(m.bounds)
    return {k:np.array(v) for k,v in d.items()}


def seated(loads,bases):
    for lo,hi in loads:
        overlap = np.minimum(hi,bases[:,1])-np.maximum(lo,bases[:,0])
        if not (np.isclose(bases[:,1,1],lo[1]) & (overlap[:,0]>0) & (overlap[:,2]>0)).any():
            return False
    return True


def test_through_arm_sockets():
    p = stock(mast(12))
    arms = p['sashihijiki']
    assert seated(arms,p['heart']) and not seated(arms,p['heart'][1:])
    assert seated(p['masu'],arms) and not seated(p['masu'],arms[1:])
    assert seated(arms[1:],p['masu']) and not seated(arms[1:],p['masu'][1:])
    for a,b in arms:
        assert a[2]<-.75 and b[2]>.75
        assert np.isclose(p['cheek'][:,1,0],a[0]).any()
        assert np.isclose(p['cheek'][:,0,0],b[0]).any()
        for c,d in np.concatenate([p['cheek'],p['heart']]):
            assert min(np.minimum(b,d)-np.maximum(a,c))<1e-7


def test_bearing_chain():
    p = stock(members())
    assert len(p['cheek'])==48*4
    assert len(p['packing'])>200
    for load,base in [('heart','sashihijiki'),('keta','sashihijiki'),('packing','keta'),
                      ('beam','tie'),('king','beam'),('spine','king')]:
        loads = p[load]
        if load=='heart':
            loads = loads[loads[:,0,1]>.55]
        assert seated(loads,p[base]), load
        assert not seated(loads,p[base][:0])
    assert not seated(p['packing'],p['keta'][1:])
    assert not seated(p['king'],p['beam'][1:])


def test_approach():
    def clear(parts):
        return all(min(np.minimum(b,[4,4,-4])-np.maximum(a,[2,0,-18]))<1e-7 for a,b in parts)
    assert clear(m.bounds for _,m in members())
    assert not clear([block(2,4,0,1,-11,-10).bounds])
