import numpy as np
from core.architecture import yukido as y
from core.architecture.timber_monuments import builder


def level(m):
    v = m.vertices.copy()
    v[:,1] -= y.PITCH*v[:,0]
    return v


def test_housed_spine():
    stock = list(y.roof_frame())
    kings = [m for r,m in stock if r=='king']
    beam = dict(stock)['spine']
    def housed():
        v = level(beam)
        for king in kings:
            k = level(king)
            hole = k[np.isclose(abs(k[:,2]),.12)]
            assert king.is_volume and king.euler_number==0 and len(hole)==8
            if not (v[:,0].min()<k[:,0].min()<k[:,0].max()<v[:,0].max() and
                    all(np.isclose(v[:,1:],p).all(1).any() for p in hole[:,1:])):
                return False
        return len(kings)==6
    assert housed()
    beam.apply_translation([2,2*y.PITCH,0])
    assert not housed()
    beam.apply_translation([-2,-2*y.PITCH,0])
    kings.pop()
    assert not housed()


def test_steps():
    stock = list(y.flight(0))
    steps = [m for r,m in stock if r=='step']
    def seated():
        return len(steps)==40 and all(np.isclose(level(m)[:,1],-.1).sum()==4 and
            np.isclose(m.bounds[1,1],.2*(i+1)) for i,m in enumerate(steps))
    assert seated()
    steps[8].apply_translation([0,.06,0])
    assert not seated()


def test_switchbacks():
    stock = [(r,m.bounds.copy()) for r,m in builder('yukido')() if r in ('step','board','hide','king')]
    assert sum(r=='hide' for r,m in stock)==2 and sum(r=='king' for r,m in stock)==48
    stairs = [m for r,m in stock if r=='step']
    boards = [m for r,m in stock if r=='board' and m[1,1]<=24]
    assert len(stairs)==320 and len(boards)==150
    def connected():
        for i in range(6):
            a = stairs[(i//3)*160+(i%3+1)*40-1]
            b = stairs[(i//3)*160+(i%3+1)*40]
            deck = boards[i*25:(i+1)*25]
            if not all(np.isclose(m[1,1],a[1,1]) for m in deck):
                return False
            for t in (a,b):
                if not np.isclose(abs(deck[0][:,0].mean()-t[:,0].mean()),1.725):
                    return False
                if not deck[0][0,2]<=t[0,2]<t[1,2]<=deck[-1][1,2]:
                    return False
        return True
    assert connected()
    boards[12][:,1] -= .3
    assert not connected()
