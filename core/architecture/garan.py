"""West pagoda / east hall garan. Metres Y up, procession from the south."""
import numpy as np

from . import kondo, precinct, sanmon
from .kigumi import block, wedged_bent
from .schema import BuildRequest


def place(stock, x, z, turn=0, scale=1):
    for role, mesh in stock:
        v = mesh.vertices.copy()*scale
        for _ in range(turn):
            v[:, [0, 2]] = v[:, [2, 0]]*[-1, 1]
        mesh.vertices[:] = v+[x, 0, z]
        yield role, mesh


def slope(role, a, b, c, d, height, thickness):
    m = block(a, b, 0, thickness, c, d)
    m.vertices[:, 1] += height(m.vertices[:, 0], m.vertices[:, 2])
    return role, m


def gallery(start, end):
    """Local ridge along X. Mitre both slopes about the corner bisectors."""
    for x in range(start+2, end, 4):
        for z in (-1.6, 1.6):
            yield 'pad', block(x-.2,x+.2,0,.22,z-.2,z+.2)
        yield from place(wedged_bent(1.6,0,.22,3.6), x, 0, 1)
        yield 'king', block(x-.13,x+.13,3.21,4.4,-.13,.13)
    for a in range(start,end,4):
        # Stretch each end bay to its mitre, keeping course joints in register.
        def bay(role, u, v, c, d, y, h, pitch=0):
            m = block(u,v,0,h,c,d)
            t, _, z = m.vertices.copy().T
            left = a + (z if a == -40 else 0)
            right = a+4 - (z if a == 36 else 0)
            m.vertices[:,0] = left+(right-left)*t
            m.vertices[:,1] += y-pitch*np.abs(z)
            yield role, m
        for i in range(8):
            yield from bay('paving',0,1,-2+i*.5,-1.5+i*.5,-.22,.22)
        for z in (-1.6,1.6):
            yield from bay('plate',0,1,z-.13,z+.13,3.6,.2)
        yield from bay('ridgebeam',0,1,-.12,.12,4.4,.2)
        yield from bay('ridge',0,1,-.14,.14,4.9,.2)
        for side in (-1,1):
            for i in range(10):
                u = i/10
                yield from bay('taruki',u+.025,u+.075,min(0,side*2.6),max(0,side*2.6),4.6,.16,.5)
                for j in range(4):
                    c,d = sorted((side*.65*j,side*.65*(j+1)))
                    yield from bay('kawara',u,u+.1,c,d,4.76,.14,.5)
        if a+6 < end:
            yield 'plaster', block(a+2.2,a+5.8,.34,2.72,-1.67,-1.53)
            for y in (.18,2.72):
                yield 'sill', block(a+2.2,a+5.8,y,y+.16,-1.71,-1.49)


def kairo():
    for turn,(x,z) in enumerate(((0,-40),(40,0),(0,40),(-40,0))):
        for start,end in (((-40,-16),(16,40)) if not turn else ((-40,40),)):
            # Stop the south arms beside the gate's outer columns.
            yield from place(gallery(start,end),x,z,turn)


def taikobashi():
    """Segmental red bridge; three arch ribs share one parabolic setting-out."""
    for s in (-1,1):
        yield 'abutment', block(-3,3,-2,0,s*8-.6,s*8+.6)
        for x in (-2,0,2):
            a,b = sorted((s*7.5,s*8))
            shoe = block(x-.18,x+.18,0,1,a,b)
            shoe.vertices[:,1] *= 2*(1-(shoe.vertices[:,2]/8)**2)+.04
            yield "shoe", shoe
            # Wedge with flat underside at the abutment.
    for i in range(32):
        z = -8+i*.5
        def arch(x,t):
            return .04+2*(1-(t/8)**2)
        for x in (-2,0,2):
            yield slope('rib',x-.18,x+.18,z,z+.5,arch,.4)
        yield slope('tread',-2.55,2.55,z,z+.5,lambda x,t: arch(x,t)+.4,.12)
        for x in (-2.3,2.3):
            for h in (.94,1.5):
                yield slope('rail',x-.08,x+.08,z,z+.5,lambda x,t: arch(x,t)+h,.1)
    for z in range(-8,9):
        for x in (-2.3,2.3):
            y = arch(x,z)+.52
            yield 'newel', block(x-.1,x+.1,y,y+1.2,z-.1,z+.1)
            yield 'gilt', block(x-.13,x+.13,y+1.2,y+1.3,z-.13,z+.13)
    for s in (-1,1):
        for i in range(2):
            a,b = sorted((s*(8+.4*i),s*(8.4+.4*i)))
            yield 'approach', block(-2.55,2.55,0,.38-.19*i,a,b)


def pavilion(gate):
    for z in (-1.4,1.4):
        for x in (-2,2):
            yield 'pad', block(x-.36,x+.36,0,.25,z-.36,z+.36)
        yield from wedged_bent(2,z,.25,3.8)
    def crown(x,z):
        return 4.5+.7*np.cos(x*np.pi/3)-.15*np.cos(x*2*np.pi/3) if gate else 5-.4*np.abs(x)
    for x in (-2,2):
        yield 'plate', block(x-.15,x+.15,3.8,crown(x,0),-2.3,2.3)
    for i in range(30):
        a = -3+i*.2
        for z in (-2.3,-1.4,1.4,2.3):
            yield slope('barge',a,a+.2,z-.08,z+.08,crown,.22)
        for j in range(12):
            z = -2.4+j*.4
            yield slope('kawara',a,a+.2,z,z+.4,lambda x,t:crown(x,t)+.22,.16)
    if not gate:
        yield 'basin', block(-1.5,1.5,0,.85,-.8,.8)
        for s in (-1,1):
            yield 'basin', block(-1.5,1.5,.85,1,s*.73-.07,s*.73+.07)
            yield 'basin', block(s*1.43-.07,s*1.43+.07,.85,1,-.66,.66)
        yield 'water', block(-1.36,1.36,.85,.95,-.66,.66)


def tower():
    from . import build
    result = build(BuildRequest(product='japanese-pagoda',variant='five-storey',seed=41))
    roles = {p.id:p.role for p in result.document.placements}
    for part in result.scene.blocks:
        yield roles[part.parameters["primitive_id"]], part.mesh.copy()


class Belfry:
    def __init__(self):
        self.parts = []
        precinct.belfry(self)

    def member(self, role, *bounds):
        self.mesh(role,block(*bounds))

    def mesh(self, role, m):
        self.parts.append((role,m))


def members():
    yield from kairo()
    yield 'paving', block(-16,16,-.22,0,-42,-38)
    yield from place(sanmon.members(),0,-40)
    yield from place(kondo.members(),6,18)
    yield from place(tower(),-22,-3,scale=1.35)
    yield from place(Belfry().parts,25,-7,scale=2)
    yield from place(pavilion(False),15,-24)
    yield from place(pavilion(True),0,-76,scale=1.45)
    yield from place(taikobashi(),0,-61)
    yield 'water', block(-44,44,-1.4,-1.3,-68.4,-53.6)
    yield 'gravel', block(-44,44,-1.6,0,-80,-69)
    yield 'gravel', block(-44,44,-1.6,-.22,-53,43)
    for x0,x1,z0,z1 in ((-38,38,-38,38),(-44,44,-53,-42),(-44,44,42,43),
                         (-44,-42,-42,42),(42,44,-42,42)):
        yield 'gravel', block(x0,x1,-.22,0,z0,z1)
