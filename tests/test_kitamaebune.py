import numpy as np
from core.architecture.kitamaebune import slip, vessel, members, block


def test_launch_grade():
    ways = [m.vertices for role,m in members() if role=='way']
    assert len(ways)==6
    assert min(v[:,2].min() for v in ways)<-28
    for v in ways:
        assert np.allclose(np.sort(v[:,1]-.08*v[:,2]),[.32]*4+[.7]*4)



def test_cradle_chain():
    parts = {}
    for role,m in slip():
        parts.setdefault(role,[]).append(m.bounds)

    def bearing(load,bases):
        for a,b in load:
            if not any(abs(a[1]-d[1])<1e-7 and min((np.minimum(b,d)-np.maximum(a,c))[[0,2]])>.1
                       for c,d in bases):
                return False
        return True

    assert len(parts['bearer'])==15
    for role,base in [('runner','way'),('keelbed','bearer'),('shore','bearer')]:
        loads = [p for p in parts[role] if p[0,1]<2]
        assert bearing(loads,parts[base])
        assert not bearing(loads,parts[base][1:])
    for side in (-1,1):
        runners = [r for r in parts['runner'] if side*r[0,0]>0]
        assert bearing(parts['bearer'],runners)
        assert not bearing(parts['bearer'],runners[1:])


def test_hatch_and_frames():
    parts = list(vessel())
    assert sum(r=='rib' for r,_ in parts)==62

    def clear(stock):
        return all(min(np.minimum(m.bounds[1],[1,7,-4.14])-np.maximum(m.bounds[0],[-1,2,-4.86]))<1e-7
                   for _,m in stock)
    assert clear(parts)
    assert not clear(parts+[('plug',block(-1,1,5,5.2,-5,-4))])
