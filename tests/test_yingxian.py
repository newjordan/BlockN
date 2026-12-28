import numpy as np
from core.architecture import yingxian as tower
from core.architecture.timber_monuments import builder


def test_dark_storeys():
    assert builder('yingxian') is tower.members
    braces = [m for r,m in tower.bay(0) if r=='brace' and m.bounds[0,1]<42]
    def crossed(parts):
        for y in range(2,42,10):
            for r in (4,10):
                slopes = []
                for m in parts:
                    x,h,z = m.vertices.T
                    if abs(z.mean()+r)<.2 and np.allclose([h.min(),h.max()],[y+7.2,y+9.36]):
                        slopes.append(np.sign(x[h==h.max()].mean()-x[h==h.min()].mean()))
                if sorted(slopes)!=[-1,1]:
                    return False
        return True
    assert crossed(braces) and not crossed(braces[1:])


def test_advancing_dou():
    stock = list(tower.cluster(0))
    arms = [m.bounds for r,m in stock if r=='ang']
    seats = [m.bounds for r,m in stock if r=='dou']
    def supported(parts):
        return all(any(np.isclose(a[1,1]+.18,b[0,1]) and a[0,2]<=b[0,2]<b[1,2]<=a[1,2]
                       for a in parts) for b in seats[1:])
    assert len(seats)==3 and supported(arms) and not supported(arms[1:])


def test_lap_fill():
    stock = [(r,m.bounds) for r,m in tower.cluster(0)]
    # A section along the arm crosses both shoulders and the housed crossarm.
    def fitted(parts):
        return all(sum(np.all(b[0]<p) and np.all(b[1]>p) for _,b in parts)==1
                   for p in ([0,5.5,z] for z in np.linspace(-10.8,-9.6,37)))
    assert fitted(stock)
    assert not fitted([(r,b) for r,b in stock if r!='gong'])
    assert not fitted(stock+[stock[2]])


def test_roof_seat():
    seat = next(m for r,m in tower.skirt(0) if r=='purlin')
    def flush(m):
        _,y,z = m.vertices.T
        return np.allclose((y-z)[y>9.45],21.55)
    assert flush(seat) and not flush(seat.apply_translation([0,.1,0]))
