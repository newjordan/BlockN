"""Imagined Gion brocade palace. Metres, Y up; oscillating reed frames."""
from math import sin, cos, pi
import trimesh
from .kigumi import block
from .shinchi import eye
from .stave import _round_stock as rod
from .woolhall import cut_stock


def reed():
    """Continuous rail through two hanging swords; opposing keys share a ramp."""
    xs = [-.3,-.14,.14,.3]
    ys = [-3,-2.85,-2.7,-2.55,-2.4,-.32]
    zs = [-.55,-.3,-.1,.1,.3,.55]
    def slot(i,j,k):
        return j==2 and k==2
    def tongue(i,j,k):
        return i==1 and 1<=j<=3
    for s in (-1,1):
        z = 2*s
        yield 'sword',cut_stock(xs,ys,zs,lambda i,j,k: 1<=k<=3 and not (
            tongue(i,j,k) or slot(i,j,k))).apply_translation([0,0,z])
        for name,a,b in [('lower',-2.7,-2.625),('upper',-2.625,-2.55)]:
            m = block(-.48,.48,a,b,z-.1,z+.1)
            for p in m.vertices:
                if p[1]==-2.625:
                    p[1] += .1*p[0]
            yield name,m
        yield 'bush',eye(.6).apply_translation([0,0,z])
    yield 'lay',cut_stock(xs[1:3],ys[1:5],[-2.55,-2.1,-1.9,1.9,2.1,2.55],
                          lambda i,j,k:not (j==1 and k in (1,3)))
    yield 'caprail',block(-.11,.11,-1.34,-1.16,-1.7,1.7)
    for j in range(-16,17):
        yield 'dent',block(-.04,.04,-2.55,-1.34,j*.1-.018,j*.1+.018)


def loom(angle):
    turn = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    for r,m in reed():
        yield r,m.apply_transform(turn)
    yield 'spindle',trimesh.creation.cylinder(.117,6,sections=24)
    for s in (-1,1):
        z = 2.65*s
        yield 'socket',eye(.54).apply_translation([0,0,z])
        yield 'upright',block(-.26,.26,-4,-.32,z-.24,z+.24)
        for x in (-2,2):
            yield 'leg',block(x-.16,x+.16,-4,-2,z-.17,z+.17)
            yield 'sill',block(min(x,0),max(x,0),-3.8,-3.57,z-.12,z+.12)
        yield 'roller',rod([2*s,-2,-2.85],[2*s,-2,2.85],.17)
    for j in range(-15,17):
        z = j*.1-.05
        yield 'silk' if j%4 else 'gold',block(-2,2,-1.83,-1.81,z-.012,z+.012)


def gallery(h):
    # Paired elliptical truss chords above the two ranks of looms.
    def point(i,d=0):
        a = pi*i/24
        return (10-d)*cos(a),h+(h*.56-d)*sin(a)
    for z in range(-48,49,6):
        yield "joist",block(-13,13,-.68,-.28,z-.26,z+.26)
        for x in (-10,10):
            yield 'ishi',block(x-.9,x+.9,-.7,0,z-.9,z+.9)
            yield 'mast',block(x-.43,x+.43,0,h,z-.43,z+.43)
            for j in range(3):
                w = .7+j*.41
                yield 'bracket',block(x-w,x+w,h-1.5+j*.5,h-1+j*.5,z-.4,z+.4)
        for i in range(24):
            for d in (0,1.25):
                yield 'arch',rod([*point(i,d),z],[*point(i+1,d),z],.19)
            yield 'web',rod([*point(i,0 if i%2 else 1.25),z],
                            [*point(i+1,1.25 if i%2 else 0),z],.13)
    for i in range(25):
        x,y = point(i)
        yield 'purlin',block(x-.16,x+.16,y-.16,y+.16,-50,50)
    for j in range(100):
        for i in range(48):
            a,b = point(i/2,-.21),point((i+1)/2,-.21)
            m = block(0,1,0,.18,j-50,j-49)
            for p in m.vertices:
                x,y = a if p[0] else b
                p[0] = x
                p[1] += y
            yield 'kawara',m
    yield 'ridge',block(-.32,.32,h*1.56+.39,h*1.56+.93,-50,50)
    for s in (-1,1):
        yield 'finial',rod([0,h*1.56+.8,49*s],[0,h*1.56+3,51*s],.31)
        yield 'keta',block(s*10-.4,s*10+.4,h-3,h-2.5,-49,49)
        for z in range(-44,45,8):
            for r,m in loom(.24*sin(z+s)):
                yield r,m.apply_translation([5*s,4,z])
    for j in range(104):
        x = -13+.25*j
        yield 'board',block(x,x+.25,-.28,0,-49,49)
    for z in (-48,48):
        yield 'nuki',block(-11,11,h-.55,h,z-.3,z+.3)
        for center in (-7,-3.5,0,3.5,7):
            for i in range(-4,5):
                for j in range(24):
                    x = center+i*.35
                    y = h-.55-j*.36
                    role = ('gold','indigo','indigo','rose','rose','gold','indigo','rose')[
                        (abs(i)+abs(j%12-6))%8]
                    yield role,block(x-.175,x+.175,y-.36,y,z-.055,z+.055)


def members():
    for s in (-1,1):
        for z in range(-48,49,6):
            a,b = sorted((s*10,s*16))
            yield "link",block(a,b,12,12.5,z-.28,z+.28)
            yield "knee",rod([a,9,z],[b,12,z],.21)
    for x,h in [(0,26),(-26,16),(26,16)]:
        for r,m in gallery(h):
            yield r,m.apply_translation([x,0,0])
