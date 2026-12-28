import numpy as np
from core.architecture.yamahoko import chassis, shed, float_frame, block


def test_closed_lashings():
    ropes = [m for r,m in chassis() if r=='hemp']
    def tied():
        ends = np.vstack([m.bounds.mean(0) + np.eye(3)[m.extents.argmax()]*
                          m.extents.max()*s/2 for m in ropes for s in (-1,1)])
        return np.all(np.unique(ends.round(6),axis=0,return_counts=True)[1]==2)
    assert len(ropes)==160 and tied()
    ropes.pop(19)
    assert not tied()


def test_bearings():
    parts = list(chassis())
    def seated():
        for role,under in [('runner','axle'),('bolster','runner'),('joist','sleeper')]:
            for r,m in parts:
                if r!=role:
                    continue
                seats = [n for k,n in parts if k==under and
                         abs(n.bounds[1,1]-m.bounds[0,1])<1e-7 and
                         min((np.minimum(n.bounds[1],m.bounds[1])-
                              np.maximum(n.bounds[0],m.bounds[0]))[::2])>0]
                if len(seats)!=2:
                    return False
        return True
    assert seated()
    for role in ('axle','runner','sleeper'):
        p = next(p for p in parts if p[0]==role)
        parts.remove(p)
        assert not seated()
        parts.append(p)


def test_rollout():
    stock = list(shed())
    lo,hi = np.array([m.bounds for _,m in float_frame('jade')]).transpose(1,0,2)
    assert lo[:,1].min()==0
    def clear():
        for x in range(-16,17,8):
            a,b = lo.min(0)+[x,0,-15],hi.max(0)+[x,0,2]
            for _,m in stock:
                if min(np.minimum(b,m.bounds[1])-np.maximum(a,m.bounds[0]))>1e-7:
                    return False
        return True
    assert clear()
    stock.append(('low lintel',block(4,12,13,14,-9,-8.6)))
    assert not clear()
