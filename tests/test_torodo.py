from collections import defaultdict
import numpy as np
from core.architecture.torodo import hanger, lantern
from core.architecture.timber_monuments import builder


def test_two_eyes():
    parts = defaultdict(list)
    for role,m in hanger(0,0):
        parts[role].append(m)
    def pinned():
        for cheek in parts['strap']:
            if not cheek.is_volume or cheek.euler_number != -2:
                return False
            v = cheek.vertices
            for name,y in [('headpin',13.856),('seatpin',11)]:
                if len(parts[name]) != 1:
                    return False
                a,b = parts[name][0].bounds
                eye = v[np.isclose(abs(v[:,1]-y),.08)]
                if not (a[2]<eye[:,2].min()<eye[:,2].max()<b[2] and
                        np.allclose([eye.min(0)[:2],eye.max(0)[:2]],[a[:2],b[:2]])):
                    return False
        return True
    assert pinned()
    pin = parts['seatpin'].pop()
    assert not pinned()
    parts['seatpin'].append(pin.apply_translation([.03,0,0]))
    assert not pinned()


def test_lamp():
    p = dict(lantern(0,0,9))
    def hung():
        return np.allclose([p[r].bounds[1,1] for r in ('tassel','gilt','silk','hood')],
                           [p[r].bounds[0,1] for r in ('gilt','silk','hood','cord')])
    assert hung()
    p['cord'].apply_translation([0,.04,0])
    assert not hung()


def test_sanctuary():
    p = defaultdict(list)
    for role,m in builder('torodo')():
        if role in ('seatpin','headpin','carrier','lath','cord','silk','target','nuki'):
            p[role].append(m.bounds.copy())
    assert len(p['target'])==4 and len(p['silk'])==len(p['cord'])==1000
    assert len(p['headpin'])==len(p['seatpin'])==44
    ties = [t for t in p['nuki'] if t[1,0]-t[0,0]>25]
    for a,b in p['headpin']:
        assert any(np.isclose(t[1,1],a[1]) and a[2]<t[0,2]<t[1,2]<b[2] for t in ties)
    def seated():
        for i,(a,b) in enumerate(p['carrier']):
            for c,d in p['seatpin'][4*i:4*i+4]:
                if not (np.isclose(d[1],a[1]) and c[2]<a[2]<b[2]<d[2]):
                    return False
            if not np.allclose(np.array(p['lath'])[:,0,1],b[1]):
                return False
        return len(p['carrier'])==11 and len(p['lath'])==25
    assert seated()
    p['carrier'][3][:,1] -= .1
    assert not seated()
    for i,(a,b) in enumerate(p['cord']):
        c,d = p['lath'][i//40]
        assert c[0]<a[0]<b[0]<d[0] and c[2]<a[2]<b[2]<d[2] and np.isclose(b[1],c[1])
