"""Kubi — imagined Nebuta guard of honour, hinged lantern busts. Y up, m."""
from .aomori_nebuta import paper, rod
from .hikone_kaidan import journal
from .kigumi import block
from .woolhall import cut_stock
from . import renritsu

SITES = [(20+12*i,10-.25*i*i,-36+.65*i*i) for i in range(-4,5)]


def standard(taper=.10):
    """Fore-and-aft stretcher with two opposing tusks below the pillow."""
    yield 'pillow',journal(-.45,.45,.21,.45)
    yield 'stanchion',cut_stock([-.45,-.22,.22,.45],[-3,-2,-1.4,-.45],[-.45,.45],
                                lambda i,j,k:(i,j)!=(1,1))
    m = cut_stock([-.22,-.11,.11,.22],[-2,-1.4],[-3,-.74,-.45,.45,.74,3],
                  lambda i,j,k:i!=1 or k not in (1,3))
    x,y,z = m.vertices.T
    mask = abs(z)==.74
    z[mask] *= 1+taper*(y[mask]+1.7)/.74
    yield 'stretcher',m
    for s in (-1,1):
        m = block(-.11,.11,-2.27,-1.13,.45,.74)
        _,y,z = m.vertices.T
        z[z>.7] += taper*(y[z>.7]+1.7)
        yield 'tusk',m.apply_scale([1,1,s])


def head(i):
    hue = ('scarlet','sea','violet')[i%3]
    yield 'sleeve',journal(-1.88,1.88,.22,.4)
    yield 'neck',block(-.39,.39,.4,6.6,-.39,.39)
    yield from paper(0,4.8,0,3.45,3.6,3,lambda k,j:'paper' if 12<=j<=23 and k<2 else 'ink')
    yield from paper(0,7.1,0,4.28,2,3.82,lambda k,j:'gold' if k==-1 else hue)
    for s in (-1,1):
        yield 'wire',rod((s*.39,4.8,0),(s*3.45,4.8,0),.1)
        yield 'ink',rod((s*.24,5.18,-3),(s*2.68,6.04,-1.94),.23)
        yield 'snow',rod((s*.56,4.74,-2.94),(s*2.22,5.08,-2.32),.32)
        yield 'ink',rod((s*1.14,4.82,-3.25),(s*1.14,4.82,-2.64),.26)
        yield 'scarlet',rod((0,3.48,-2.8),(s*1.56,3.06,-2.16),.14)
        for k in range(5):
            yield 'ink',rod((s*(.12+k*.13),3.96,-2.95),(s*(1.4+k*.31),4.22-.16*k,-2.53+.23*k),.09)
        for k in range(12):
            a,b = k/12,(k+1)/12
            def horn(t):
                return s*(.26+4.3*t),7+4.7*t**2,-3.82+.74*t
            yield 'gold',rod(horn(a),horn(b),.37-.30*a)
    yield 'gold',rod((0,7,-3.6),(0,7,-4.1),.65)


def moving():
    for i,p in enumerate(SITES):
        for role,m in head(i):
            yield role,m.apply_translation(p)


def members():
    yield from renritsu.members()
    yield 'street',block(-36,76,-.4,0,-45,-12)
    for i,(x,h,z) in enumerate(SITES):
        yield 'axle',journal(-3,3,.21).apply_translation((x,h,z))
        yield 'ishi',block(x-5,x+5,0,.6,z-3,z+3)
        for s in (-1,1):
            u = x+2.4*s
            for role,m in standard():
                yield role,m.apply_translation((u,h,z))
            yield 'pier',block(u-.45,u+.45,.6,h-3,z-.45,z+.45)
            for d in (-1,1):
                yield 'brace',rod((u,h-3.9,z),(u,h-2,z+2.8*d),.14)
            for j in range(7):
                y = h-4.9+.54*j
                a = x+s*(4.64-.1*j)
                yield 'gold',block(a-.95,a+.95,y,y+.09,z-2.4,z+2.4)
                yield 'ink',block(a-.95,a+.95,y+.09,y+.54,z-2.4,z+2.4)
                for k in range(8):
                    b = a-.8+.23*k
                    yield 'scarlet',block(b-.05,b+.05,y+.14,y+.48,z-2.48,z-2.4)
        for k in range(16):
            a = x-3.2+.4*k
            yield 'sea' if k%4 else 'gold',block(a,a+.4,.6,h-2.21,z-2.6,z-2.31)
        for s in (-1,1):
            u = x+2.4*s
            yield "cleat",block(u-.24,u+.24,h-4.22,h-3,z-2.05,z-.45)
        for j in range(3):
            yield 'nuki',block(x-3.3,x+3.3,h-3.2-.51*j,h-3.0-.51*j,z-2.31,z-2.05)
    yield from moving()
