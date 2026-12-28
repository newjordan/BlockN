import numpy as np
from core.architecture.amida import crossing, canopy, wing
from core.architecture.timber_monuments import builder


def test_notched_ring():
    stock = list(crossing())
    def seated(parts):
        if sorted(r for r,m in parts)!=['haunch','haunch','saddle','spoke']:
            return False
        beam,left,right,seat = [m for r,m in parts]
        for x in (7,8):
            for z in (-.2,.2):
                if not np.any(np.all(np.isclose(beam.vertices,[x,seat.bounds[1,1],z]),axis=1)):
                    return False
        return (np.allclose(seat.bounds,[[7,14,-.2],[8,14.5,.2]]) and
                np.isclose(left.bounds[1,2],beam.bounds[0,2]) and
                np.isclose(right.bounds[0,2],beam.bounds[1,2]))
    assert seated(stock) and not seated(stock[:-1])
    stock[0][1].apply_translation([0,-.1,0])
    assert not seated(stock)


def test_hung_vault():
    parts = list(canopy())
    assert sum(r=='petal' for r,m in parts)==768
    def supported():
        hangers = [m for r,m in parts if r=='hanger']
        return len(hangers)==4 and all(any(np.isclose(h.bounds[1,1],b.bounds[0,1]) and
            np.all(h.bounds[0,::2]>=b.bounds[0,::2]) and np.all(h.bounds[1,::2]<=b.bounds[1,::2])
            for r,b in parts if r=='binder') for h in hangers)
    assert supported()
    next(m for r,m in parts if r=='binder').apply_translation([1,0,0])
    assert not supported()


def test_ascending_walks():
    assert builder('amida').__module__.endswith('.amida')
    boards = [m for r,m in wing() if r=='walk']
    def continuous():
        return all(np.allclose(m.bounds[:,0],[i/4,(i+1)/4]) and
                   np.isclose((m.vertices[:,1]+.15*m.vertices[:,0]).max(),level)
                   for level,row in ((0,boards[:160]),(4,boards[160:])) for i,m in enumerate(row))
    assert len(boards)==320 and continuous()
    boards[180].apply_translation([0,-.3,0])
    assert not continuous()
