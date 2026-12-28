"""Kiso River castle of five channels. Invented timber combs, Y up in metres."""
from . import tenshukaku
from .garan import place
from .kigumi import _V, block, sori, mitesaki, wedged_bent
from .woolhall import cut_stock


def hanger(lift, pull=0.):
    """Withdraw opposed folding wedges before moving the five-eye suspension bar."""
    if not (0 <= lift <= 3.2 and 0 <= pull <= 1.6):
        raise ValueError('travel')
    if pull < 1.4 and abs(lift-.8*round(lift/.8)) > 1e-9:
        raise ValueError('keys still in eye')
    levels = [3.8]+[8-.8*i+h for i in reversed(range(5)) for h in (0,.32)]+[9]
    bar = cut_stock([-.4,-.17,.17,.4],levels,[-.3,.3],lambda i,j,k: i!=1 or j%2==0)
    yield 'rack',bar.apply_translation([0,lift,0])
    for top in (False,True):
        key = block(-.17,.17,8,8.32,-1.1,1.1)
        _,y,z = key.vertices.T
        face = (y<8.1) if top else (y>8.1)
        y[face] = 8.16+.1*z[face]
        z += -pull if top else pull
        yield 'fold' if top else 'sole',key


def comb(index):
    lift = .8*index
    for s in (-1,1):
        yield from place(hanger(lift),4*s,0)
        yield 'bed',block(-6.67,6.67,7.4,8,.65*s-.3,.65*s+.3)
    yield 'header',block(-6.65,6.65,3.2+lift,3.8+lift,-.32,.32)
    for i in range(-10,11):
        tooth = block(.63*i-.15,.63*i+.15,-1,3.2,-.15,.15)
        for p in tooth.vertices:
            if p[1]<0:
                p[1] += p[2]+.15
        yield 'pale',tooth.apply_translation([0,lift,0])


def pavilion(index, high):
    yield from comb(index)
    head = 16 if high else 13
    for x in (-7,7):
        for z in (-4,-.65,.65,4):
            yield 'pier',block(x-.33,x+.33,1,7.4,z-.3,z+.3)
        yield 'transom',block(x-.33,x+.33,7.4,8,-4.4,4.4)
        yield from place(wedged_bent(4,0,8,head),x,0,1)
    for s in (-1,1):
        for x in (-5,-2,2,5):
            yield 'joist',block(x-.13,x+.13,7.6,8,*sorted((s*.95,s*4.55)))
        for i in range(12):
            z = s*(1.1+.3*i)
            span = 6.8 if i in (9,10) else 8
            runs = [(-span,-4.25),(-3.75,3.75),(4.25,span)] if i<6 else [(-span,span)]
            for a,b in runs:
                yield 'board',block(a,b,8,8.16,z-.15,z+.15)
        yield 'rail',block(-6.8,6.8,9.45,9.65,s*4-.12,s*4+.12)
        for i in range(-13,14):
            x = i*.5
            yield 'baluster',block(x-.055,x+.055,8.16,9.45,s*4-.06,s*4+.06)
        yield 'lintel',block(-7.25,7.25,head,head+.4,s*4-.21,s*4+.21)
        for x in (-6,-3,0,3,6):
            yield from mitesaki(x,head+.4,4*s,s)
        yield 'purlin',block(-7,7,head+2.2,head+2.31,s*5.8-.28,s*5.8+.28)
    for role,m in sori(7.98,6.4,6.15,4,head+2.5,12):
        # Copy the underside of the second rafter course into fitted bearing shoes.
        if role=='taruki' and abs(abs(m.vertices[:,2].mean())-(6.4-1.5*6.15/12)) < 1e-7 and abs(m.vertices[:,0].mean())<7:
            shoe = m.copy()
            shoe.vertices[:,1] -= .18
            shoe.vertices[_V==0,1] = head+2.31
            yield 'shoe',shoe
        yield role,m
    yield 'ridge',block(-2,2,head+6.5,head+6.95,-.28,.28)
    yield from tenshukaku.hafu(-6.4,head+2.7,high)


def members():
    yield 'water',block(-56,56,-.2,0,-48,58)
    yield 'bank',block(-18,18,-2,0,11,46)
    yield from place(tenshukaku.members(),0,30)
    for i,x in enumerate(range(-32,33,16)):
        yield from place(pavilion((0,2,4,3,1)[i],i%2==0),x,0)
    for x in range(-40,41,16):
        yield 'ishi',block(x-1.55,x+1.55,-2,1,-5,5)
        # Straight chord stations fan out downstream into separate raceways.
        for i in range(10):
            z = -5-4*i
            a = x*(1+.025*i)
            yield 'pile',block(a-.23,a+.23,-2,1.6,z-.22,z+.22)
            for h in (.2,.84):
                m = block(-.15,.15,h,h+.34,z-4,z)
                m.vertices[:,0] += a+(z-m.vertices[:,2])*x*.025/4
                yield 'boom',m
