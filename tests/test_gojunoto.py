import numpy as np
from core.architecture import gojunoto as tower
from core.architecture.timber_monuments import builder


def test_pendant():
    assert builder('gojunoto') is tower.members
    (_,mast),(_,pin),*_ = tower.suspension()
    assert mast.is_volume and np.isclose(mast.bounds[0,1]-1,.38)
    tunnel = mast.vertices[abs(mast.vertices[:,2])<.6]

    def fit():
        return len(tunnel)==8 and np.allclose(np.unique(tunnel[:,1:],axis=0),
                                             np.unique(pin.vertices[:,1:],axis=0))
    assert fit()
    pin.apply_translation([0,-.04,0])
    assert not fit()


def test_saddles():
    stock = list(tower.suspension())
    pin = stock[1][1].bounds
    posts = [m.bounds for r,m in stock if r=='heartpost']
    saddles = [m.bounds for r,m in stock if r=='saddle']

    def supported():
        return all(b[1,1]==pin[0,1] and pin[0,0]<b[0,0]<b[1,0]<pin[1,0]
                   and sum(p[1,1]==b[0,1] and b[0,0]<p[0,0]<p[1,0]<b[1,0]
                           and b[0,2]<p[0,2]<p[1,2]<b[1,2] for p in posts)==2
                   for b in saddles)
    assert len(saddles)==2 and supported()
    posts.pop()
    assert not supported()


def test_transfer_well():
    for i in range(4):
        parts = list(tower.transfer(7-i*.75,1+8*i))
        deck = [m.bounds for r,m in parts if r in ('board','joist')]

        def clear():
            return all(np.any((b[0,::2]>=.89)|(b[1,::2]<=-.89)) for b in deck)
        assert clear()
        deck.append(tower.block(-2,2,8,8.3,-.1,.1).bounds)
        assert not clear()


def test_nine_rings():
    parts = list(tower.sorin())
    rings = [m for r,m in parts if r=='kurin']
    spokes = [m for r,m in parts if r=='spoke']

    def tied():
        return all(sum(np.isclose(m.centroid[1],rim.centroid[1]) and
                       np.isclose(abs(m.bounds[:,::2]).max(),rim.bounds[1,0]-.14)
                       for m in spokes)==4 for rim in rings)
    assert len(rings)==9 and tied()
    spokes.pop(12)
    assert not tied()
