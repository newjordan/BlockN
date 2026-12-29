"""Kanazawa Chigiri — speculative snow garden. Sliding butterfly-stitched collars.
Metres, Y up. Stay envelopes assume payout, not elastic rope mechanics.
"""
from . import renritsu
from .garan import place
from .kanazawa_tsuri import pine, pole, point
from .chichibu import roundwood
from .woolhall import block, cut_stock

SITES = [(20+15*i,-58+1.5*abs(i)) for i in range(-3,4)] + [(20+15*i,-24) for i in range(-3,4)]


def collar(flare=.09):
    """Two through butterflies resist opening; crosshead runs in a stopped slot."""
    if not .05<=flare<=.12:
        raise ValueError('flare')
    for side in (-1,1):
        m = cut_stock([0,.21,.42,.84],[14.5,14.9,15.1,15.5],
                      [-.84,-.63,-.47,-.21,-.1,.1,.21,.47,.63,.84],
                      lambda i,j,k: not (i==0 and 3<=k<=5 or i<2 and k in (1,7) or j==1 and k==4))
        x,_,z = m.vertices.T
        mask = (abs(z)>.4)&(abs(z)<.7)&(x<=.42)
        z[mask] += (z[mask]-.55*(2*(z[mask]>0)-1))*flare/.08*x[mask]/.42
        yield 'jaw',m.apply_scale([side,1,1])
    for s in (-1,1):
        m = cut_stock([-.42,-.21,0,.21,.42],[14.5,15.5],[-.08,.08],lambda *a:True)
        x,_,z = m.vertices.T
        z *= 1+abs(x)*flare/(.42*.08)
        yield 'stitch',m.apply_translation([0,0,.55*s])
    yield 'runner',block(-1,1,14.9,15.1,-.1,.1)


def mast():
    return cut_stock([-.2,.2],[0,10.9,15.1,20],[-.2,-.1,.1,.2],lambda i,j,k:j!=1 or k!=1)


def fan():
    yield from collar()
    # Open annular crown: never cap the sliding bore.
    for i in range(36):
        a,b = point(i,1.35,15.63),point(i+1,1.35,15.63)
        yield 'rim',pole(a,b,.13)
        if i%3==0:
            yield 'spoke',pole(point(i,.49,15.63),a,.13)
        yield 'light',pole(a,point(i,1.35,16.04),.1)
    for i in range(36):
        yield 'stay',pole(point(i,6,5),point(i,1.35,15.63),.048)


def moving():
    for x,z in SITES:
        yield from place(fan(),x,z)


def members():
    yield from renritsu.members()
    yield 'ice',block(-38,78,-.55,-.12,-67,-13)
    for x,z in SITES:
        yield 'bank',roundwood(6.8,.5,x,-.54,z)
        yield 'snow',roundwood(6.6,.04,x,-.04,z)
        yield from place([('guide',mast())],x,z)
        yield from place(((r,m) for r,m in pine() if r!='mast'),x,z)
    for s in (-1,1):
        for i in range(110):
            x = -35+i
            if s==1: yield "board",block(x,x+1,-.18,.32,-42,-38)
            if i%3==0:
                z = -40+s*1.92
                yield 'post',block(x-.12,x+.12,.32,1.55,z-.12,z+.12)
                yield 'light',block(x-.19,x+.19,1.55,2.14,z-.19,z+.19)
                if i<108:
                    yield 'rail',block(x,x+3,1.12,1.24,z-.08,z+.08)
    yield from moving()
