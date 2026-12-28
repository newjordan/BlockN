import numpy as np
from core.architecture import gakudo
from core.architecture.timber_monuments import builder


def test_lattice():
    assert builder('gakudo') is gakudo.members
    stock = list(gakudo.ceiling())
    def seats(role):
        # Each notch has four inside corners at the mating plane.
        return sorted(tuple(p) for r,m in stock if r==role for p in m.vertices.round(6) if p[1]==8.16)
    def locked():
        return len(seats('rib'))==285*4 and seats('rib')==seats('crossrib')
    assert locked()
    stock[3][1].apply_translation([.04,0,0])
    assert not locked()
    stock[3][1].apply_translation([-.04,0,0])
    stock.pop(18)
    assert not locked()


def test_pontoons():
    stock = list(gakudo.bridge())
    def supported():
        for upper,lower,n in [('walk','runner',4),('runner','capbeam',6),('capbeam','float',1)]:
            for role,m in stock:
                if role!=upper:
                    continue
                a,b = m.bounds
                if sum(np.isclose(a[1],h[1]) and (np.minimum(b,h)[::2]>np.maximum(a,l)[::2]).all()
                       for r,p in stock if r==lower for l,h in [p.bounds])!=n:
                    return False
        return True
    assert supported()
    stock.pop(2)
    assert not supported()


def test_music_tower():
    parts = list(gakudo.music_tower())
    drum = next(m for r,m in parts if r=='barrel')
    def hung():
        return all(np.isclose(m.bounds[1-i,0],drum.bounds[i,0]) for i,m in
                   enumerate(m for r,m in parts if r=='axle'))
    assert hung()
    drum.apply_translation([.1,0,0])
    assert not hung()
