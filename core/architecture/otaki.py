"""Ōtaki forest railway fantasia: three grades reversed by transverse traversers.
Y up. The two moving decks are shown docked at opposite ends of their travel.
"""
from functools import lru_cache
from .kigumi import block
from .uto import bored


def lock():
    """Half cap in local transverse X. Twin flitches bear on a shouldered pile."""
    for role,a,b,c,d in [('flitch',-3.6,1,-.36,-.12),('blade',-.36,.36,-.12,.12),
                         ('flitch',-3.6,1,.12,.36)]:
        m = bored(a,b,-.36,.36,c,d,0)
        x,y,z = m.vertices.T
        x[abs(x)<.05] *= 2.5
        slot = abs(y)<.05
        y[slot] *= 2-.8*z[slot]
        yield role,m
    key = block(-.1,.1,-.08,.08,-.58,.58)
    key.vertices[:,1] *= 1-.4*key.vertices[:,2]
    yield 'wedge',key
    for l,r in [(-3.6,-.36),(.36,1)]:
        yield 'packing',block(l,r,-.36,.36,-.12,.12)


def bent(h):
    for side in (-1,1):
        for role,m in lock():
            # Local (x,y,z) -> (-z,y,x), reflected for the other pile.
            m.vertices[:] = m.vertices[:,[2,1,0]] * [-1,1,1]
            yield role,m.apply_scale([1,1,side]).apply_translation([0,h-.36,side*3.6])
        z = side*3.6
        yield 'pile',block(-.36,.36,0,h-.72,z-.36,z+.36)
        yield 'ishi',block(-.68,.68,-.9,0,z-.68,z+.68)
    lifts = int(h/4)
    for i in range(lifts):
        y = .32+i*4
        for s in (-1,1):
            x = s*.45
            yield 'tie',block(x-.09,x+.09,y,y+.28,-4,4)
            if i+1<lifts:
                m = block(x-.09,x+.09,y+.29,y+.57,-3.8,3.8)
                m.vertices[:,1] += (3.8+s*m.vertices[:,2])*.45
                yield 'brace',m


@lru_cache(None)
def track(slope):
    """Four metre panel; inside running faces exactly 762 mm apart."""
    def stock():
        for s in (-1,1):
            for z in (.43,1.5,2.7):
                yield 'stringer',block(0,4,0,.48,s*z-.19,s*z+.19)
            for w,y,t in [(.08,.68,.71),(.02,.71,.8),(.05,.8,.84)]:
                yield 'steel',block(0,4,y,t,s*.431-w,s*.431+w)
            for y in (.72,1.24,1.69):
                yield 'rail',block(0,4,y,y+.09,s*2.99-.055,s*2.99+.055)
            for x in (.25,2.25):
                yield 'guard',block(x-.07,x+.07,.63,1.78,s*2.87-.075,s*2.87+.075)
        for j in range(8):
            x = .25+.5*j
            yield 'sleeper',block(x-.11,x+.11,.48,.68,-1.6,1.6)
            for s in (-1,1):
                for z in (.33,.532):
                    yield 'spike',block(x-.035,x+.035,.68,.74,s*z-.02,s*z+.02)
        for j in range(24):
            for s in (-1,1):
                yield 'board',block(j/6,(j+.97)/6,.48,.63,s*2.25-.65,s*2.25+.65)
    parts = list(stock())
    for _,m in parts:
        m.vertices[:,1] += slope*m.vertices[:,0]
    return parts


def grade(i,x):
    return 18+6*i+(-1)**i*x/16


def transfer(s,travel):
    """A sliding 16 m table on five transverse ways, with nine metres throw."""
    if not 0<=travel<=9:
        raise ValueError('outside traverser')
    h,z = (21,9-travel) if s==1 else (27,-travel)
    mid = s*4.5
    for i in range(5):
        x = s*(48.8+3.6*i)
        for k in (-1,0,1):
            c = mid+7*k
            yield 'ishi',block(x-.7,x+.7,-.9,0,c-.7,c+.7)
            yield 'pier',block(x-.43,x+.43,0,h-1.4,c-.43,c+.43)
        for y in range(1,h-2,4):
            for a in (-1,1):
                m = block(x+a*.53-.1,x+a*.53+.1,y,y+.29,mid-7,mid+7)
                m.vertices[:,1] += (7+a*(m.vertices[:,2]-mid))*.25
                yield 'brace',m
        yield 'way',block(x-.47,x+.47,h-1.4,h-.6,mid-8,mid+8)
        yield 'steel',block(x-.08,x+.08,h-.6,h-.5,mid-8,mid+8)
        for a in (-2,2):
            yield 'runner',block(x-.18,x+.18,h-.5,h-.3,z+a-.46,z+a+.46)
        yield 'truck',block(x-.29,x+.29,h-.3,h,z-3,z+3)
    for j in range(4):
        for role,m in track(0):
            yield role,m.copy().apply_translation([s*56-8+j*4,h,z])
    yield 'buffer',block(s*63.8-.12,s*63.8+.12,h+.84,h+1.62,z-1,z+1)


def members():
    yield 'river',block(-38,38,-2,-.74,-19,19)
    for i in range(3):
        z = 9-9*i
        for x in range(-48,49,4):
            h = grade(i,x)
            for role,m in bent(h):
                yield role,m.apply_translation([x,0,z])
            if x==48:
                continue
            for role,m in track((-1)**i/16):
                yield role,m.copy().apply_translation([x,h,z])
            for y in range(1,int(min(h,grade(i,x+4)))-4,4):
                for s in (-1,1):
                    c = z+s*4.05
                    m = block(x-.16,x+4.16,y,y+.25,c-.09,c+.09)
                    m.vertices[:,1] += (2+s*(m.vertices[:,0]-x-2))*.8
                    yield 'wind',m
                    yield 'ledger',block(x,x+4,y-.44,y-.16,c-.09,c+.09)
    for s in (-1,1):
        yield from transfer(s,4.5-4.5*s)
