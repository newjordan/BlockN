"""Ryūkyū-inspired harbour citadel. Y up; ships enter from negative Z."""
from core.architectural_geometry import extrude_profile
from . import shuri
from .kigumi import block, mitesaki, sori, wedged_bent
from .renritsu import placed


def crest():
    """Opposed hooked scarfs with a transverse draw key and rising dragon tails."""
    for s in (-1, 1):
        edge = [(1, 0), (1, .16), (.76, .16), (.76, .32),
                (s*.09, .32), (s*.14, .52), (-.76, .52),
                (-.76, .64), (-1, .64), (-1, .8)]
        sweep = [(s*x, .16*(x-4)**2) for x in (4, 4.5, 5, 5.5, 6)]
        yield 'scarf' if s<0 else 'hook', extrude_profile(
            edge + [(x,y+.8) for x,y in sweep] + sweep[::-1], .68)
        yield from shuri.dragons(s*5.75, 0, 1.35, 2.6)
    yield 'draw', extrude_profile([(-.09,.32),(.09,.32),(.14,.52),(-.14,.52)], 1.1)


def audience():
    for floor in (3, 10):
        for z in (-4, 0, 4):
            yield from wedged_bent(8,z,floor,floor+4)
            for x in (-8,-4,4,8):
                if abs(x)==4:
                    for a,b in ((0,3.35),(3.61,4)):
                        yield 'hashira',block(x-.2,x+.2,floor+a,floor+b,z-.2,z+.2)
                yield from mitesaki(x,floor+4,z,1 if z>=0 else -1)
            yield 'beam',block(-8.4,8.4,floor+5.8,floor+6.2,z-.24,z+.24)
        for i in range(-16,17):
            yield 'joist',block(i*.5-.1,i*.5+.1,floor+6.2,floor+6.8,-5,5)
        for s in (-1,1):
            for i in range(-40,40):
                if floor==3 and abs(i)<10:
                    continue
                x = i*.2
                yield 'renji',block(x,x+.07,floor,floor+3.35,s*4-.07,s*4+.07)
            for x in (-6,6):
                yield from shuri.dragons(x,s*5.4,floor,5.8)
                yield 'teal',block(x-.3,x+.3,floor+5.8,floor+6.2,s*4.8-1,s*4.8+1)
    for i in range(40):
        yield 'board',block(-9,9,9.8,10,-5+i*.25,-4.75+i*.25)
    yield from sori(10.6,6.6,2,1.2,9.35,9)
    yield from sori(10,6,5.9,4,16.8,22)
    for i in range(-4,5):
        yield 'king',block(i-.1,i+.1,16.8,20.96,-.2,.2)
    for role,m in crest():
        yield role,m.apply_translation([0,20.96,0])


def ascent():
    # 48 treads between the harbour and the upper audience court.
    for i in range(48):
        z, h = 6+i*.5, 3+(i+1)*.1875
        yield 'step',block(-2,2,h-.16,h,z,z+.5)
        for s in (-1,1):
            x = s*1.8
            yield 'string',block(x-.15,x+.15,h-.65,h-.16,z,z+.5)
            yield 'railpost',block(x-.06,x+.06,h,h+1,z+.19,z+.31)
    for s in (-1,1):
        x = s*2.24
        for i in range(9):
            z, h = 6+3*i, 3+1.125*i
            yield 'pier',block(x-.22,x+.22,0,h+3.6,z-.2,z+.2)
            yield 'gold',block(x-.28,x+.28,h+3.6,h+3.8,z-.25,z+.25)
            if i<8 and s<0:
                yield 'bearer',block(-2.06,2.06,h-.82,h-.4625,z,z+.18)
        def sloped(m):
            m.vertices[:,1] += (m.vertices[:,2]-6)*.375
            return m
        yield 'gold',sloped(block(s*1.8-.1,s*1.8+.1,4.09,4.23,6,30))
        yield 'teal',sloped(block(x-.2,x+.2,6.8,7.1,6,30))
        for i in range(80):
            z = 6+i*.3
            for j in range(10):
                a,b = sorted((s*j*.3,s*(j+1)*.3))
                m = block(a,b,7.1,7.24,z,z+.3)
                m.vertices[:,1] += .42*(2.24-abs(m.vertices[:,0]))
                yield 'kawara',sloped(m)


def members():
    yield 'sea',block(-36,36,-.6,0,-24,30)
    for s in (-1,1):
        x = s*16
        for j in range(6):
            for i in range(10):
                a = x-11+2.2*i
                yield 'ishi',block(a,a+2.2,j*.5,j*.5+.5,-9+j*.4,6)
        yield from placed(audience(),x,0)
        yield from placed(ascent(),x,0)
    for i in range(40):
        yield 'board',block(-7,7,9.8,10,-5+i*.25,-4.75+i*.25)
    for z in (-4,0,4):
        yield 'beam',block(-7.8,7.8,9.1,9.8,z-.3,z+.3)
    for s in (-1,1):
        for i in range(55):
            a = -6.8+i*.25
            yield 'railpost',block(a,a+.1,10,11.2,s*4.7-.07,s*4.7+.07)
        yield 'gold',block(-7,7,11.2,11.36,s*4.7-.12,s*4.7+.12)
    for j in range(16):
        for i in range(24):
            a = -27+i*2.25
            yield 'ishi',block(a,a+2.25,j*.75,(j+1)*.75,30,76-j*.24)
    for role,m in shuri.members():
        if role not in ('ishi','approach','landing'):
            yield role,m.apply_translation([0,9,54])
