import numpy as np
from core.architecture.gangi import arcade, row, block


def test_covered_walk():
    stock = [(r,m.bounds) for r,m in arcade()]
    def clear():
        for r,(a,b) in stock:
            if np.all(a<[-4.6,2.5,30]) and np.all(b>[-6.7,.141,-30]):
                return False
        for role in ('walk','shingle'):
            spans = sorted((a[2],b[2]) for r,(a,b) in stock if r==role and a[0]<=-6.7 and b[0]>=-4.6)
            if not np.allclose([-30]+[b for a,b in spans],[a for a,b in spans]+[30]):
                return False
        return True
    assert clear()
    stock.append(('crate',block(-6,-5,.14,1,0,1).bounds))
    assert not clear()
    stock.pop()
    stock.pop(next(i for i,(r,_) in enumerate(stock) if r=='shingle'))
    assert not clear()


def test_double_seats():
    parts = list(arcade())
    seats = [m for r,m in parts if r=='packer']
    rafters = [m for r,m in parts if r=='rafter']
    def seated():
        for m in rafters:
            a,b = m.bounds
            pair = [s for s in seats if a[2]<s.vertices[:,2].mean()<b[2]]
            if len(pair)!=2:
                return False
            for s in pair:
                v = s.vertices[s.vertices[:,1]>s.bounds[0,1]]
                if not np.allclose(v[:,1],a[1]+(v[:,0]-a[0])/9.5):
                    return False
        return True
    assert seated()
    seats.pop(112)
    assert not seated()


def test_gallery_landing():
    stock = [(r,m.bounds) for r,m in row(True) if r in ('tread','board')]
    for z in (-25,26):
        flight = sorted((b[1],a[0],b[0]) for r,(a,b) in stock if r=='tread' and a[2]<z<b[2])
        def linked():
            return len(flight)==20 and np.allclose(np.diff([0]+[y for y,x,u in flight]),.2) and all(
                np.isclose(p[1],q[2]) for p,q in zip(flight,flight[1:])) and any(
                r=='board' and a[2]<z<b[2] and np.allclose(b[:2],[flight[-1][1],4]) for r,(a,b) in stock)
        assert linked()
        flight.pop(9)
        assert not linked()
