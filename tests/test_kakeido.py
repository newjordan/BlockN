import numpy as np
from core.architecture import kakeido
from core.architecture.timber_monuments import builder


def test_hook_faces():
    stock = dict(kakeido.scarf())
    def seated():
        return ('toe' in stock and np.allclose(stock['heel'].vertices[1:9],
                                              stock['toe'].vertices[9:1:-1]))
    assert seated() and np.isclose(sum(m.volume for m in stock.values()),1.08)
    stock['toe'].apply_translation([.05,0,0])
    assert not seated()
    del stock['toe']
    assert not seated()


def test_cantilever():
    arms = [m for r,m in kakeido.trestle() if r=='arm']
    def continuous():
        if len(arms)!=32:
            return False
        a = np.array([m.bounds for m in arms]).reshape(4,8,2,3)
        return (np.allclose(a[:,:-1,1,1],a[:,1:,0,1]) and
                np.allclose(a[:,-1,1,:2],[12,19]) and np.allclose(a[:,0,0,1],15))
    assert continuous()
    arms[4].apply_translation([0,.12,0])
    assert not continuous()
    arms.pop()
    assert not continuous()


def test_open_sluices():
    leaves = []
    seams = 0
    for n,(role,m) in enumerate(builder('kakeido')(),1):
        seams += role=='toe'
        if role=='water':
            surface = m.bounds[1,1]
        if role=='gate':
            leaves.append(m)
    assert n>10000 and seams==264 and len(leaves)==12
    def open_both():
        return min(m.bounds[0,1] for m in leaves)>surface
    assert open_both()
    leaves[6].apply_translation([0,-.5,0])
    assert not open_both()
