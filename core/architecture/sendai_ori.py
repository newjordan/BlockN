"""Sendai Ori — imagined Tanabata procession nave, metres Y up."""
from math import pi
import trimesh
from .garan import slope
from .woolhall import block, cut_stock
from .yamagata_hana import spin

BENTS = range(-48,49,6)
DYES = ('rose','azure','lime','saffron','iris')
DROPS = [(x,z) for z in BENTS for x in range(-12,13,6)]


def scarf(w=.13):
    """Alternating tables stop axial separation; two vertical square drifts."""
    xs = [-16,-3,-2,-1-w,-1+w,1-w,1+w,2,3,16]
    for west in (True,False):
        def keep(i,j,k):
            if k==1 and i in (3,5):
                return False
            return (j < (3,1,2,2,2,2,2,1,0)[i]) == west
        yield 'west' if west else 'east',cut_stock(xs,[16,16.35,16.85,17.2],[-.5,-w,w,.5],keep)
    for x in (-1,1):
        yield 'drift',block(x-w,x+w,15.8,17.4,-w,w)


def bent():
    yield from scarf()
    for s in (-1,1):
        x = 15*s
        yield 'ishi',block(x-1,x+1,-.5,.5,-1,1)
        yield 'red',block(x-.55,x+.55,.5,14,-.55,.55)
        for j in range(5):
            a,b = (.8+.35*j,.48) if j%2==0 else (.48,1.5)
            yield 'gold' if j%2 else 'nuki',block(x-a,x+a,14+j*.4,14.4+j*.4,-b,b)
        for i in range(5):
            u = i*3
            def height(x,z):
                return 17.2+9*(1-abs(x)/15)
            a,b = sorted((u*s,(u+3)*s))
            yield slope('chord',a,b,-.39,.39,height,.6)
            if i:
                yield upright(s*u,height)
            if i == 4:
                continue
            lo,hi = sorted((s*(u+.2),s*(u+2.8)))
            yield slope('brace',lo,hi,-.15,.15,lambda x,z:17.2+(9-.6*u-.55)*(u+2.8-abs(x))/2.6,.36)
    yield 'king',block(-.2,.2,17.2,26.08,-.21,.21)


def upright(x,height):
    m = block(x-.2,x+.2,17.2,19,-.19,.19)
    v = m.vertices
    top = v[:,1]>19-.01
    v[top,1] = height(v[top,0],0)
    return 'strut',m


def bay():
    for s in (-1,1):
        for j in range(12):
            z = j*.5
            for i in range(6):
                a,b = sorted((s*i*3,s*(i+1)*3))
                yield slope('taruki',a,b,z+.16,z+.34,lambda x,z:27.1-.6*abs(x),.3)
                for k in range(3):
                    yield slope('kawara',a+k,a+k+1,z,z+.5,lambda x,z:27.4-.6*abs(x),.14)
            yield 'board',block(-14,0,-.3,0,z,z+.5) if s<0 else block(0,14,-.3,0,z,z+.5)
        for i in range(5):
            x = s*(1+3*i)
            yield slope('keta',x-.19,x+.19,0,6,lambda x,z:26.8-.6*abs(x),.3)
        x = 15*s
        for h in (2,7,12):
            yield 'red',block(x-.2,x+.2,h,h+.3,.55,5.45)
        for j in range(24):
            z = .6+j*.2
            yield 'lattice',block(x-.08,x+.08,7.3,12,z,z+.09)
        for j in range(6):
            yield 'silk',block(x-.06,x+.06,2.3,7,.6+j*.8,1.37+j*.8)
    yield 'gold',block(-.24,.24,27.54,27.94,0,6)


def ribbons():
    """Six links per streamer; each transform inherits all previous bends."""
    for n,(x,z) in enumerate(DROPS):
        for j in range(6):
            h = 14-1.6*j
            yield 'spine',block(x-.045,x+.045,h-1.6,h,z-.045,z+.045)
            for i in range(12):
                a = i*pi/6
                for role,m in spin([('gold',block(.0,.91,h-.18,h-.1,-.022,.022)),
                                    (DYES[(n+i%2)%5] if j!=4 else 'silk',
                                     block(.91,.95,h-1.54,h-.06,-.21,.21))],a):
                    yield role,m.apply_translation([x,0,z])


def members():
    for z in BENTS:
        for r,m in bent():
            yield r,m.apply_translation([0,0,z])
    for z in range(-48,48,6):
        for r,m in bay():
            yield r,m.apply_translation([0,0,z])
    for n,(x,z) in enumerate(DROPS):
        yield DYES[n%5],trimesh.creation.icosphere(subdivisions=2,radius=1).apply_translation([x,15,z])
    yield from ribbons()
