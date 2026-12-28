"""Hakata-inspired seven-district festival palace. Invented knock-down yokes, Y up."""
from .kigumi import block, sori
from .mino import lantern


def yoke(pin=0., travel=0.):
    """Square drift through both hanger cheeks and a continuous sliding pole.

    Pull to +X before running the pole out toward the parade ground (-Z).
    """
    if pin < 0 or travel < 0 or (travel and pin < .66):
        raise ValueError('withdraw drift clear of pole first')
    yield 'drift', block(pin-.48,pin+.48,.95,1.05,-.05,.05)
    for role,a,b,h,l in [('hanger',-.36,-.18,.32,.38),('pole',-.18,.18,.18,5),
                         ('hanger',.18,.36,.32,.38)]:
        d = -travel if role=='pole' else 0
        for low,high in [(1-h,.95),(1.05,1+h)]:
            yield role,block(a,b,low,high,d-l,d+l)
        for low,high in [(-l,-.05),(.05,l)]:
            yield role,block(a,b,.95,1.05,d+low,d+high)
    yield 'shoe',block(-.36,.36,.46,.68,-.38,.38)
    yield 'caprail',block(-.36,.36,1.32,1.54,-.38,.38)


def tower(levels, silk):
    for x in (-2,-.66,.66,2):
        for role,m in yoke():
            yield role,m.apply_translation([x,0,0])
        for z in (-2,2):
            yield 'stand',block(x-.29,x+.29,0,.82,z-.32,z+.32)
            yield 'pad',block(x-.23,x+.23,1.18,1.54,z-.24,z+.24)
    for z in (-2,0,2):
        yield 'sill',block(-3,3,1.54,1.84,z-.24,z+.24)
    y = 1.84
    for j in range(levels):
        r = 3-.36*j
        for i in range(24):
            a = r*(i/12-1)
            yield 'board',block(a,a+r/12,y,y+.18,-r,r)
        for s in (-1,1):
            for t in (-1,1):
                x,z = s*(r-.14),t*(r-.14)
                yield 'lacquer',block(x-.14,x+.14,y+.18,y+2.98,z-.14,z+.14)
            for turn in (0,1):
                def face(a,b,lo,hi,w):
                    u,v = s*(r-.14)-w,s*(r-.14)+w
                    return block(u,v,y+lo,y+hi,a,b) if turn else block(a,b,y+lo,y+hi,u,v)
                yield 'gold',face(.28-r,r-.28,2.62,2.98,.14)
                pitch = (2*r-.56)/12
                for k in range(12):
                    a = .28-r+k*pitch
                    yield 'renji',face(a,a+.045,.18,2.62,.08)
                    yield silk if (k+j)%3 else 'paper',face(a+.045,a+pitch,.18,2.62,.04)
                    yield 'gold',face(a+.06,a+pitch-.02,1.18,1.62,.06).apply_translation(
                        [s*.11,0,0] if turn else [0,0,s*.11])
        yield from sori(r+.74,r+.74,1.1,1.05,y+2.98,4)
        y += 4.19
    yield 'crown',block(.36-r,r-.36,y,y+.22,.36-r,r-.36)
    yield 'mast',block(-.09,.09,y+.22,y+2.8,-.09,.09)
    for i in range(7):
        w = .76-.08*i
        yield 'gold',block(-w,w,y+.4+i*.3,y+.54+i*.3,-w,w)


def members():
    yield 'ishi',block(-46,46,-1,0,-9,45)
    for i,silk in enumerate(('indigo','lacquer','jade','lacquer','indigo','jade','lacquer')):
        for role,m in tower(5-abs(i-3)//2-(i%2==0),silk):
            yield role,m.apply_translation([11*(i-3),0,0])
    for x in (-31,0,31):
        for role,m in lantern(10 if x else 16,0,True):
            yield role,m.apply_translation([x,0,26])
