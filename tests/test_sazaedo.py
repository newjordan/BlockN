import numpy as np
from core.architecture.sazaedo import flight, crossing, SUMMIT, block


def test_two_routes():
    # Trace the actual walking boards by angular bay and vertical rank.
    bays = [list(flight(i)) for i in range(48)]
    def continuous():
        decks = []
        for bay in bays:
            levels = sorted(m.bounds[1,1] for r,m in bay if r=='tread' and
                            m.bounds[0,0]<6<m.bounds[1,0])
            if len(levels)!=6 or min(np.diff(levels))<3.29:
                return False
            decks.append(levels)
        for start in (0,24):
            y = [decks[(start+i)%48][i//24] for i in range(144)]
            if y[0]!=1.2 or y[-1]!=SUMMIT or not np.allclose(np.diff(y),[0]*2+[.15]*140+[0]):
                return False
        return True
    assert continuous()
    bays[13].remove(next(p for p in bays[13] if p[0]=='tread' and p[1].bounds[0,0]<6<p[1].bounds[1,0]))
    assert not continuous()


def test_radial_bearings():
    parts = list(flight(8))
    def carried():
        ties = [m.bounds for r,m in parts if r=='nuki']
        return all(any(a[0]<m.bounds[0,0] and b[0]>m.bounds[1,0] and
                       abs(b[1]-m.bounds[0,1])<1e-7 for a,b in ties)
                   for r,m in parts if r=='tread')
    assert carried()
    parts.remove(next(p for p in parts if p[0]=='nuki'))
    assert not carried()


def test_crossing():
    parts = list(crossing())
    def open_span():
        for r,m in parts:
            if r=='bridge' and sum(abs(n.bounds[1,1]-m.bounds[0,1])<1e-7
                                   for k,n in parts if k=='bolster')!=2:
                return False
            if min(np.minimum(m.bounds[1],[3.4,SUMMIT+2.2,.54])-
                   np.maximum(m.bounds[0],[-3.4,SUMMIT+.12,-.54]))>1e-7:
                return False
        return True
    assert open_span()
    parts.append(('bar',block(-.1,.1,23,24,-1,1)))
    assert not open_span()
    parts.pop()
    parts.remove(next(p for p in parts if p[0]=='bolster'))
    assert not open_span()
