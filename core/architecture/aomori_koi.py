"""Aomori Koi — speculative castle-town parade, rocking carp lanterns. Metres Y up."""
from math import cos, sin, pi
import trimesh
from .garan import place
from .jokamachi import yaguramon
from .woolhall import cut_stock, block

BAYS = range(-44,45,22)


def rocker(taper=.08):
    """Square arbor through the hinoki spine; mirrored outboard tusks drive from +X."""
    xs = [-.48,-.31,.31,.48]
    ys = [-.48,-.16,.16,.48]
    zs = [-3.5,-.88,-.6,.6,.88,3.5]
    yield 'spine',cut_stock([-.75,*xs[::3],.75],[-.86,-.48,.48,4],[-.6,.6],
                            lambda i,j,k: (i,j)!=(1,1))
    shaft = cut_stock(xs,ys,zs,lambda i,j,k: j!=1 or k not in (1,3))
    def draw(m):
        for v in m.vertices:
            if abs(v[2])==.88:
                v[2] *= 1+taper*v[0]/.88
        return m
    yield 'arbor',draw(shaft)
    for s in (-1,1):
        yield 'tusk',draw(block(-1,1,-.16,.16,*sorted((s*.6,s*.88))))


def carp(index):
    yield from rocker()
    for s in (-1,1):
        yield 'journal',trimesh.creation.cylinder(.38,1.5,sections=32).apply_translation([0,0,s*4.25])
    # Individually bent paper gores, with fine bamboo hoops beneath each course.
    def radius(t):
        return .48+2.31*sin(pi*t)**.7*(.63+.68*t)
    for i in range(40):
        for j in range(32):
            for hoop in (False,True):
                m = block(0,.1 if hoop else 1,0,1,-.12 if hoop else -.05,-.05 if hoop else 0)
                for v in m.vertices:
                    t,a = (i+v[0])/40,(j+v[1])*pi/16
                    r = radius(t)+v[2]
                    v[:] = -6+12*t,4+r*cos(a),-.8*r*sin(a)
                dye = 'ivory' if 11<=j<=20 else ('vermilion','cyan','sun')[index%3]
                if (i+3*(j//4)+index)%17<4:
                    dye = 'sun' if index%3!=2 else 'vermilion'
                yield 'bamboo' if hoop else dye,m
    for x in (-6,6):
        yield 'sun',trimesh.creation.cylinder(.48,.15,segment=[[x-.075,4,0],[x+.075,4,0]])
    for s in (-1,1):
        for role,r,z in [('sun',.85,1.31),('ink',.58,1.52),('ivory',.18,1.69)]:
            yield role,trimesh.creation.cylinder(r,.28).apply_translation([4.1+(r<.2)*.2,4.35,s*z])
        for i in range(18):
            m = block(-1,0,0,1,-.09,.09)
            for v in m.vertices:
                u,t,z = -v[0],(i+v[1])/18,v[2]
                v[:] = -6-u*(1.15+.95*t),4+s*(.34*t+u*(.32+2.63*t)),s*z
            yield 'sun' if i%4==0 else 'vermilion',m
    for i in range(24):
        x = -4+i*.3
        yield 'sun' if i%3==0 else 'vermilion',block(x,x+.29,5,6.1+2*sin(pi*(i+.5)/24),-.11,.11)


def tribune():
    yield from place(yaguramon(),0,16,scale=1.9)
    for s in (-1,1):
        z = s*4.2
        yield 'sill',block(-4,4,0,.58,z-.75,z+.75)
        yield 'nuki',block(-.56,.56,.58,4.25,z-.4,z+.4)
        for i in range(32):
            m = block(.41,.8,0,1,z-.45,z+.45)
            for v in m.vertices:
                r,a = v[0],(i+v[1])*pi/16
                v[:2] = r*cos(a),5+r*sin(a)
            yield 'brass',m
    for j in range(6):
        z,h = -7-j*1.15,.5+j*.55
        for i in range(88):
            x = -11+i*.25
            yield 'tread',block(x,x+.25,0,h,z-1.15,z)
        for i in range(20):
            x = -10+i
            if abs(x)>1:
                yield 'seat',block(x-.44,x+.44,h,h+.34,z-.98,z-.35)
    for x in (-9,9):
        yield 'nuki',block(x-.18,x+.18,0,11,7,7.36)
        for j in range(8):
            yield 'sun' if j%2 else 'vermilion',trimesh.creation.cylinder(.65,.97,sections=12,
                segment=[[x,3+j,7.18],[x,3.97+j,7.18]])
    for i in range(44):
        yield 'approach',block(-11+i*.5,-10.5+i*.5,-.25,0,-14,24)


def members():
    for x in BAYS:
        yield from place(tribune(),x,0)
    for i,x in enumerate(BAYS):
        for role,m in carp(i):
            yield role,m.apply_translation([x,5,0])
