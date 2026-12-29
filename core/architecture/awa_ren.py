"""Awa Odori study: seven folding stands around a five-storey dance beacon. Y up, m."""
from math import pi, tau, tan
import trimesh
from .garan import place, slope
from .gojunoto import members as beacon
from .kigumi import block
from .nagasaki_jaodori import eye
from .woolhall import cut_stock, brace


def stop():
    """Cross-keyed bolster. Shear only the upper wall of the passage for draw."""
    xs = [-2.64,-2.42,-2.08,-1.86]
    ys = [-1.22,-.98,-.76,-.59,-.4]
    zs = [-.62,-.26,.26,.62]
    def taper(m):
        for p in m.vertices:
            if abs(p[1]+.76)<1e-8:
                p[1] += .07*p[2]
        return m
    yield 'bolster',taper(cut_stock(xs,ys,zs,lambda i,j,k:
        j==3 or not (i==1 and (k==1 or j==1))))
    yield 'tenon',taper(cut_stock(xs,[-7,*ys[:3],-.59],zs,lambda i,j,k:
        j==0 or (i==k==1 and j!=2)))
    yield 'draw',taper(block(xs[1],xs[2],ys[1],ys[2],-.86,.86))


def comb(angle):
    rot = trimesh.transformations.rotation_matrix(-angle,[0,0,1])
    for j in range(-3,4):
        moving = j%2==0
        yield ('finger' if moving else 'root'),eye(-1 if moving else 1,
            -angle if moving else 0,j*.18-.085,j*.18+.085)
    yield 'pin',trimesh.creation.cylinder(.15,1.28,sections=32)
    for s in (-1,1):
        yield 'button',trimesh.creation.cylinder(.23,.08,sections=32).apply_translation([0,0,.68*s])
    yield 'anchor',block(.85,4,-.4,.4,-.63,.63)
    yield 'heel',block(-3,-.85,-.4,.4,-.63,.63).apply_transform(rot)
    yield from stop()


def flight():
    for z in range(-12,13,3):
        yield slope('stringer',-11,-3,z-.34,z+.34,lambda x,v:.4*(x+3)-.4,.8)
    for j in range(8):
        x,h = -4-j,.55-.4*j
        for z in range(-12,12,3):
            for k in range(4):
                yield 'board',block(x+k/4,x+(k+1)/4,h-.15,h,z,z+3)
            yield 'riser',block(x,x+.12,h-.50,h-.15,z,z+3)
            if z in (-9,6):
                yield 'tread',block(x+.5,x+1,h,h+.2,z,z+3)
            else:
                for d in (.24,2.76):
                    yield 'leg',block(x+.56,x+.8,h,h+.38,z+d-.08,z+d+.08)
                yield 'bench',block(x+.43,x+.93,h+.38,h+.49,z,z+3)
                for k in range(5):
                    yield 'mat',block(x+.44,x+.92,h+.49,h+.54,z+k*.6+.02,z+k*.6+.58)


def stand(angle):
    if not 0<=angle<=pi/2:
        raise ValueError('outside folding arc')
    rot = trimesh.transformations.rotation_matrix(-angle,[0,0,1])
    for role,m in flight():
        yield role,m.apply_transform(rot).apply_translation([0,7,0])
    for z in range(-12,13,3):
        for role,m in comb(angle):
            yield role,m.apply_translation([0,7,z])
        yield 'ishi',block(-3,-1.5,-.5,0,z-.8,z+.8)
        yield 'pier',block(1.4,2.4,0,6.6,z-.5,z+.5)
        yield 'ishi',block(1.1,2.7,-.5,0,z-.8,z+.8)
        for x in (-12,6):
            yield 'ishi',block(x-.75,x+.75,-.5,0,z-.75,z+.75)
            yield 'hashira',block(x-.36,x+.36,0,18,z-.36,z+.36)
            for s in (-1,1):
                yield 'knee',brace(x,15,z,1.8*s,3)
            yield 'hijiki',block(x-2,x+2,18,18.48,z-.5,z+.5)
        yield 'nuki',block(-14,8,18.48,19,z-.28,z+.28)
        for x in range(-13,8,2):
            yield 'king',block(x-.14,x+.14,19,roof(x,z),z-.14,z+.14)
    for x in (-13,7):
        yield 'pole',block(x-.15,x+.15,17.6,18,-14,14)
        for j in range(-27,28):
            z = j*.5
            yield 'cord',block(x-.03,x+.03,16.8,17.6,z-.03,z+.03)
            for k,r in enumerate((.13,.19,.23,.19,.13)):
                yield ('paper' if j%4 else 'gold'),block(x-r,x+r,15.8+.2*k,16+.2*k,z-r,z+r)
    for i in range(-14,8):
        for j in range(-56,56):
            yield slope('kawara',i,i+1,j/4,(j+1)/4,roof,.2)
        for j in range(-14,14):
            yield slope('rib',i,i+1,j,j+.14,lambda x,z:roof(x,z)+.2,.14)
    for j in range(-14,14):
        yield slope('ridge',-3.3,-2.7,j,j+1,lambda x,z:roof(-3,z)+.34,.6)


def roof(x,z):
    return 19.4+.045*(11-abs(x+3))**2+1.8*(z/14)**6


def members():
    yield from beacon()
    for i in range(7):
        turn = trimesh.transformations.rotation_matrix(i*tau/7,[0,1,0])
        for role,m in place(stand((0,30,65,0,90,45,0)[i]*pi/180),45,0):
            yield role,m.apply_transform(turn)
        for j in range(60):
            m = block(11,32,-.26,0,j/60-.5,(j+1)/60-.5)
            m.vertices[:,2] *= 2*tan(pi/7)*m.vertices[:,0]
            yield 'dance',m.apply_transform(turn)
