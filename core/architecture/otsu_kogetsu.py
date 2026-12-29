"""Ōtsu Kogetsu — imaginary Lake Biwa moon procession. Metres, Y up."""
import trimesh
from .awa_fusuma import pavilion
from .bonsho import rod
from .garan import place, slope
from .woolhall import block, cut_stock

STATIONS = range(-40,41,20)
PIVOTS = [(s*10,3.5,z) for z in STATIONS for s in (-1,1)]


def axle():
    """Thread square spindle through both beam eyes; drive vertical cotters from above."""
    x = [-.54,-.25,-.09,.09,.25,.54]
    y = [-.5,-.25,.25,.5]
    z = [-3.6,-2.3,-2.08,-1.92,-1.7,1.7,1.92,2.08,2.3,3.6]
    yield 'shaft',cut_stock(x[1:5],y[1:3],z,lambda i,j,k:i!=1 or k not in (2,6))
    for k in (1,5):
        yield 'heel',cut_stock(x,y,z[k:k+4],lambda i,j,k:
                               (j!=1 or i in (0,4)) and (i!=2 or k!=1))
        yield 'cotter',block(-.09,.09,-.72,.68,z[k+1],z[k+2])


def arch(x):
    return 1.65*(1-((9.98-x)/9.44)**2)


def leaf():
    yield from axle()
    for s in (-1,1):
        yield "sill",block(-.53,.54,.26,.36,1.65*s-.05,1.65*s+.05)
    for i in range(3):
        a = -.66+.4*i
        yield "tread",block(a,a+.4,.26,.36+.16*i,-1.6,1.6)
    for i in range(32):
        a,b = .54+.295*i,.54+.295*(i+1)
        yield slope('board',a,b,-2.55,2.55,lambda x,z:arch(x)+.5,.18)
        for s in (-2,2):
            yield slope('beam',a,b,s-.3,s+.3,lambda x,z:arch(x)-.5,1)
            for h in (1.12,1.8):
                yield slope('red',a,b,s-.08,s+.08,lambda x,z:arch(x)+h,.14)
            if i%4==0 or i==31:
                yield 'red',block(a,a+.18,.68+arch(a),2+arch(a),s-.1,s+.1)
                yield 'gold',rod((a+.09,2+arch(a),s),(a+.09,2.2+arch(a),s),.14)


def barge():
    yield 'keel',block(-1.8,1.8,-.4,.65,-6,6)
    for s in (-1,1):
        for j in range(16):
            a = -6+j*.75
            side = slope('red',a,a+.75,1.8,2,lambda x,z:.012*x*x-.25,1.4)
            yield from place([side],0,0,s%4)
        for z in range(-4,5):
            yield 'gold',rod((s*1.6,.65,z),(s*1.6,2,z),.08)
            yield 'lamp',rod((s*1.6,2,z),(s*1.6,2.7,z),.29)
    yield 'mast',rod((0,.65,0),(0,10,0),.22)
    yield 'moon',rod((-.18,8,0),(.18,8,0),2.7)
    yield from place([('halo',trimesh.creation.annulus(2.7,3,.28,sections=64).apply_translation([0,8,0]))],0,0,1)


def procession():
    for x,y,z in PIVOTS:
        yield from place(((r,m.apply_translation([0,y,0])) for r,m in leaf()),x,z,2 if x>0 else 0)
    yield from place(barge(),0,-60)


def members():
    yield 'water',block(-14,14,-1,0,-69,69)
    for x,y,z in PIVOTS:
        for d in (-3.12,3.12):
            yield 'pile',block(x-.48,x+.48,-1,y-.55,z+d-.45,z+d+.45)
            yield 'race',trimesh.creation.annulus(.36,.64,.75,sections=48).apply_translation([x,y,z+d])
    for s in (-1,1):
        x = 23*s
        yield 'bank',block(x-9,x+9,-1,3.3,-60,60)
        for z in STATIONS:
            yield 'landing',block(12.4*s-1.6,12.4*s+1.6,2.5,3.5,z-2.52,z+2.52)
        for z in (-40,0,40):
            for r,m in place(pavilion(19,9,11,7,32),x,z,1):
                yield r,m.apply_translation([0,3.3,0])
            for j in range(100):
                a = z-20+j*.4
                yield 'board',block(x-9,x+9,3.3,3.5,a,a+.4)
            for j in range(5):
                a,h = x+s*(j*1.45-2.9),3.85+j*.41
                yield 'bench',block(a-.65,a+.65,3.5,h,z-17,z+17)
                for k in range(34):
                    b = z-17+k
                    yield 'mat',block(a-.58,a+.58,h,h+.09,b,b+.97)
            for j in range(-17,18,2):
                a = x-s*7
                yield 'cord',rod((a,11,z+j),(a,14.5,z+j),.04)
                yield 'lamp',rod((a,9.6,z+j),(a,11,z+j),.56)
    yield from procession()
