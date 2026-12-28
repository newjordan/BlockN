from collections import Counter
import numpy as np
from core.architecture.sakagura import block, members, press, vat


def test_cooperage():
    parts = list(vat(0,0))
    def closed(stock):
        # Every outside stave corner shared twice; each hoop meets those same arrises.
        def ring(h,r):
            return Counter(tuple(v[[0,2]].round(6)) for _,m in stock for v in m.vertices
                           if abs(v[1]-h)<1e-6 and abs(np.hypot(v[0],v[2])-r)<1e-6)
        base = ring(0,1.44)
        return (len(base)==32 and set(base.values())=={2} and
                all(ring(h,1.44)==base for h in (.18,.48,1.35,2.25,2.52,2.7)))
    assert closed(parts)
    assert not closed(parts[1:])
    assert not closed(parts[:1]+parts[2:])


def test_press_load_chain():
    parts = list(press(0))
    def seated(stock):
        def meets(lower,upper):
            return any(abs(b[1]-c[1])<1e-7 and all(min(b[i],d[i])>max(a[i],c[i]) for i in (0,2))
                       for r,m in stock if r==lower for a,b in [m.bounds]
                       for k,n in stock if k==upper for c,d in [n.bounds])
        return all(meets(*pair) for pair in [('bag','lid'),('lid','ram'),('ram','lever'),
                   ('lever','pivot'),('lever','strap'),('sling','strap'),
                   ('saddle','sling'),('saddle','weight')])
    assert seated(parts)
    for role in ('pivot','ram','sling','weight'):
        assert not seated([p for p in parts if p[0]!=role])


def test_lofts_and_vat_aisle():
    stock = list(members())
    counts = Counter(r for r,_ in stock)
    assert (counts['tray'],counts['mash'],counts['lever'])==(48,24,6)
    def sound(parts):
        props = [m.bounds for r,m in parts if r=='prop']
        for role,m in parts:
            a,b = m.bounds
            if role=='summer' and sum(abs(d[1]-a[1])<1e-6 and c[2]>=a[2] and d[2]<=b[2]
                                      for c,d in props)!=4:
                return False
            if min(np.minimum(b,[.49,2.4,6])-np.maximum(a,[-.49,0,-33]))>0:
                return False
        return True
    assert sound(stock)
    stock.remove(next(p for p in stock if p[0]=='prop'))
    assert not sound(stock)
    assert not sound([('cask',block(-1,1,0,1,0,1))])
