"""Mountain saw house. Y up, metres. Wheel and crank axes point inland (+Z)."""
from math import cos, sin, pi, sqrt
import trimesh
from .kigumi import block, wedged_bent


def shaft(x, y, a, b, radius):
    return trimesh.creation.cylinder(radius, b-a, sections=32).apply_translation([x,y,(a+b)/2])


def radial(x, angle, r, R, width, a, b):
    m = block(r,R,-width/2,width/2,a,b)
    m.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))
    return m.apply_translation([x,4.5,0])


def wheel(angle):
    yield 'axle', shaft(0,4.5,-13,-4.1,.3)
    for z in (-12.4,-9,-5.7):
        yield 'pier', block(-.55,.55,0,4.2,z-.35,z+.35)
    for z in (-11.9,-10.1):
        yield 'boss', shaft(0,4.5,z-.16,z+.16,.65)
        for i in range(40):
            t = angle+i*pi/20
            if i%4 == 0:
                yield 'spoke', radial(0,t,.63,3.52,.26,z-.09,z+.09)
            # Felloes cut on radial seams.
            m = block(3.48,4,-1,1,z-.1,z+.1)
            m.vertices[:,1] *= m.vertices[:,0]*sin(pi/40)/cos(pi/40)
            m.apply_transform(trimesh.transformations.rotation_matrix(t,[0,0,1]))
            yield 'felloe', m.apply_translation([0,4.5,0])
    for i in range(40):
        t = angle+i*pi/20
        yield 'bucket', radial(0,t,3.54,4,.08,-11.8,-10.2)
        yield 'sole', radial(0,t+pi/40,3.46,3.54,.55,-11.8,-10.2)


def gears(angle):
    # Replaceable cogs, pitch circles 2:1; pinion gap faces the bull cog at zero.
    for x,n,t in ((0,48,angle),(3,24,pi/24-2*angle)):
        r = n/24
        yield 'web', shaft(x,4.5,-5.18,-4.82,r-.115)
        for i in range(n):
            yield 'cog', radial(x,t+i*2*pi/n,r-.13,r+.085,.112,-5.15,-4.85)
    yield 'arbor', shaft(3,4.5,-6,-3.22,.19)
    for z in (-5.6,-3.8):
        yield 'pedestal', block(2.6,3.4,0,4.31,z-.22,z+.22)


def sash(angle):
    t = pi/24-2*angle
    x,y = 3+.48*cos(t),4.5+.48*sin(t)
    h = y+sqrt(3.2**2-(x-3)**2)
    yield 'crank', radial(3,t,-.22,.62,.33,-3.45,-3.22)
    yield 'pin', shaft(x,y,-3.45,-2.8,.11)
    yield 'pitman', trimesh.creation.cylinder(.105,segment=[[x,y,-3],[3,h,-3]])
    yield 'pin', shaft(3,h,-3.22,-2.78,.09)
    for level in (h,h+3):
        yield 'yoke', block(1.9,4.1,level-.12,level+.12,-3.16,-2.84)
    for s in (-1,1):
        c = 3+s
        yield 'stile', block(c-.1,c+.1,h+.12,h+2.88,-3.12,-2.88)
        for d in (-.22,.22):
            yield 'clamp', block(c-.14,c+.14,11.31,11.35,*sorted((-3+d,-3+.1*(1 if d>0 else -1))))
            yield 'guide', block(c-.14,c+.14,6.8,11.35,-3+d-.06,-3+d+.06)
    yield 'blade', block(2.98,3.02,h+.12,h+2.88,-3.1,-2.9)
    for i in range(36):
        m = block(2.98,3.02,0,.035,-2.9,-2.84)
        m.vertices[:,1] -= .6*(m.vertices[:,2]+2.9)
        yield 'tooth', m.apply_translation([0,h+.21+i*.074,0])


def leat():
    for x in range(-23,-3,3):
        for role,m in wedged_bent(1,x,0,8.8):
            m.vertices[:] = m.vertices[:,[2,1,0]]*[1,1,-1]+[0,0,-11]
            yield role,m
    for z in (-12,-10):
        yield 'runner', block(-24,.5,8.8,9.12,z-.2,z+.2)
    for i in range(98):
        x = -24+i*.25
        yield 'trough', block(x,x+.25,9.12,9.24,-12.2,-9.8)
    for z in (-12.1,-9.9):
        yield 'bank', block(-24,.5,9.24,9.84,z-.1,z+.1)
    yield 'water', block(-24,.5,9.24,9.6,-12,-10)
    yield 'water', block(.5,.78,8.53,9.6,-11.75,-10.25)


def shed():
    for z in range(-6,19,3):
        yield from wedged_bent(6,z,0,12)
        yield 'king', block(-.2,.2,11.61,15,-.18+z,.18+z)
        for x in (-6,6):
            yield 'ishi', block(x-.42,x+.42,-.44,0,z-.42,z+.42)
            yield 'stilt', block(x*.9-.2,x*.9+.2,0,8.38,z-.2,z+.2)
    for x in (-5.4,5.4):
        yield 'runner', block(x-.2,x+.2,8.38,8.8,-6.5,18.5)
    for i in range(100):
        z = -6.5+i*.25
        for a,b in ([(-5.8,1.7),(4.3,5.8)] if -3.5<=z<-2.5 else [(-5.8,5.8)]):
            yield 'board', block(a,b,8.8,9,z,z+.25)
    for x in (1.7,4.3):
        yield 'runner', block(x-.16,x+.16,8.4,8.8,-4.5,-1.5)
    for z in (-4.5,-1.5):
        yield 'header', block(-5.2,5.2,8,8.4,z-.15,z+.15)
        for x in (-5,5):
            yield 'stilt', block(x-.15,x+.15,0,8,z-.15,z+.15)
    for x in (2.55,3.45):
        yield 'feed', block(x-.13,x+.13,9,9.2,-2.5,16)
    yield 'log', shaft(3,9.83718,-2.45,12,.65)
    for x in (-6,0,6):
        y = 15-.5*abs(x)
        m = block(x-.16,x+.16,y,y+.42,-8,20)
        top = m.vertices[:,1]>y
        m.vertices[top,1] = 15.42-.5*abs(m.vertices[top,0])
        yield 'plate', m
    for s in (-1,1):
        for i in range(70):
            z = -8+i*.4
            m = block(*sorted((0,8*s)),15.42,15.7,z,z+.14)
            m.vertices[:,1] -= .5*abs(m.vertices[:,0])
            yield 'rafter', m
            for j in range(16):
                for k in range(2):
                    m = block(*sorted((s*j*.5,s*(j+1)*.5)),15.7,15.84,z+k*.2,z+k*.2+.2)
                    m.vertices[:,1] -= .5*abs(m.vertices[:,0])
                    yield 'kawara', m
        for i in range(90):
            z = .3+i*.19
            yield 'louvre', block(s*5.8-.06,s*5.8+.06,9,11.35,z,z+.12)


def members(angle=0):
    yield from shed()
    yield from leat()
    yield from wheel(angle)
    yield from gears(angle)
    yield from sash(angle)
