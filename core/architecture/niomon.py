"""Mountain Niōmon study. Three gate floors between two independent stair viaducts."""
import trimesh
from . import sanmon, kondo
from .garan import place, slope
from .kigumi import block, sori


def lift(parts, y):
    for role, m in parts:
        m.vertices[:,1] += y
        yield role, m


def guardian(sign):
    """Faceted paired temple protectors, one fist lifted, behind the gate grilles."""
    x = sign*10
    yield 'pedestal', block(x-1.8,x+1.8,0,.65,-4,-.5)
    for s in (-1,1):
        yield 'jamb', block(x+s*1.87-.07,x+s*1.87+.07,0,6.8,-4,.2)
    yield 'panel', block(x-1.8,x+1.8,0,6.8,0,.2)
    def carving(u,h,z,w,r,d,role='lacquer'):
        m = trimesh.creation.icosphere(subdivisions=1)
        m.vertices[:] = m.vertices*[w,r,d]+[x+sign*u,h,z-2.4]
        return role,m
    for s in (-1,1):
        yield carving(.65*s,.86,-.22,.41,.21,.7)
        yield carving(.65*s,1.53,0,.32,.72,.37)
        yield carving(.49*s,2.32,0,.47,.73,.49)
        yield carving(.93*s,4,0,.47,.69,.53)
        yield carving(1.23*s,4+.56*s,-.35,.32,.62,.38)
        yield carving(1.28*s,4+1.09*s,-.54,.37,.38,.42)
        yield carving(.17*s,5.13,-.46,.105,.064,.064,'gold')
    yield carving(0,3.32,0,.79,1.1,.61)
    yield carving(0,4,0,1.11,.69,.65)
    yield carving(0,2.76,0,1,.41,.71,'gold')
    yield carving(0,5.12,0,.53,.69,.54)
    yield carving(0,5.83,0,.31,.32,.34,'hair')
    yield carving(0,4.91,-.49,.17,.084 if sign>0 else .023,.069,'hair')


def tower():
    for role,m in sanmon.members():
        if role in ('gable','strut','tie','purlin','munagi','kawara','taruki','fascia','ridge'):
            m.vertices[:,1] += 8.58
        yield role,m
    yield from lift(sanmon.balcony(),8.58)
    yield from lift(sanmon.frame(9.62,16,True),8.58)
    yield from lift(((r,m) for r,m in sanmon.screens() if m.bounds[0,1]>=9.62),8.58)
    for y in (8.7,17.28):
        yield from sori(17,10,2.4,.48,y)
    for sign in (-1,1):
        yield from guardian(sign)


def seat():
    """Level post head, fork cheeks and a driven shoe converting to 2:7 pitch."""
    yield 'shaft',block(-.3,.3,-3,0,-.3,.3)
    for a in (-.3,.15):
        yield 'ear',block(a,a+.15,0,.53,-.3,.3)
    shoe = block(-.15,.15,0,.25,-.42,.42)
    top = shoe.vertices[:,1]>0
    shoe.vertices[top,1] += shoe.vertices[top,2]*2/7
    yield 'shoe',shoe


def gallery():
    def grade(x,z):
        return 6+z*2/7
    for i in range(120):
        z = -21+i*.35
        yield 'tread',block(-2,2,i*.1-.02,i*.1+.1,z,z+.35)
        for s in (-1,1):
            x = 1.75*s
            pack = block(x-.15,x+.15,-1,i*.1-.02,z,z+.35)
            mask = pack.vertices[:,1]==-1
            pack.vertices[mask,1] = grade(x,pack.vertices[mask,2])-.16
            yield 'pack',pack
        for j in range(-8,8):
            yield slope('kawara',j*.4,j*.4+.4,z,z+.35,lambda x,z: grade(x,z)+5-.4*abs(x),.13)
    for s in (-1,1):
        x = s*1.75
        yield slope('stringer',x-.2,x+.2,-21,21,lambda x,z: grade(x,z)-.56,.4)
        # The inner face of each side post abuts the stair edge.
        x = s*2.3
        yield slope('runner',x-.15,x+.15,-21,21,lambda x,z: grade(x,z)+3.25,.41)
        for h in (.45,1.03):
            yield slope('rail',x-.44 if s>0 else x+.3,x-.3 if s>0 else x+.44,-21,21,lambda x,z: grade(x,z)+h,.13)
        for i in range(12):
            z = -19.25+3.5*i
            y = grade(x,z)
            yield 'ishi',block(x-.52,x+.52,-1.6,-1.3,z-.52,z+.52)
            yield 'pier',block(x-.3,x+.3,-1.3,y,z-.3,z+.3)
            yield from lift(place(seat(),x,z),y+3)
            a,b = sorted((1.42*s,2*s))
            yield slope('corbel',a,b,z-.25,z+.25,lambda x,z: grade(x,z)-.85,.29)
    for i in range(60):
        z = -20.65+.7*i
        yield slope('rafter',-2.4,2.4,z-.08,z+.08,lambda x,z: grade(x,z)+3.66,.18)
        for s in (-1,1):
            a,b = sorted((0,s*2.4))
            yield slope('blade',a,b,z-.08,z+.08,lambda x,z: grade(x,z)+4.8-.4*abs(x),.2)
        yield slope('king',-.1,.1,z-.08,z+.08,lambda x,z: grade(x,z)+3.84,.96)


def members():
    yield from lift(tower(),6)
    yield from lift(place(kondo.members(),0,39),12)
    for s in (-1,1):
        yield from place(gallery(),21*s,0)
    yield 'ishi',block(-17,17,-1.6,6,-9,9)
    yield 'ishi',block(-25,25,-1.6,12,21,54)
    for base,start in ((0,-21),(6,9)):
        for i in range(30):
            z = start+i*.4
            yield 'approach',block(-7,7,-1.6,base+.2*(i+1),z,z+.4)
