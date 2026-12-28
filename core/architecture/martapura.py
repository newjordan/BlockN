"""Imagined Martapura river bazaar, Banjarmasin. Y up, metres; still-water poses."""
from math import pi, sin
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block


def guide(tide):
    """Four reversibly half-lapped cheeks and replaceable rubbing shoes."""
    if not -2 <= tide <= 2:
        raise ValueError('outside guide stroke')
    yield 'pile',block(-.4,.4,-6,4,-.4,.4)
    yield 'stop',block(-.86,.86,4,4.3,-.86,.86)
    for k in range(4):
        turn = rotation_matrix(k*pi/2,[0,1,0])
        y = tide+.4*(k%2)
        for name,m in [
            ('lap',block(-1,1,y,y+.4,.55,1)),
            ('web',block(-.55,.55,tide+.4*(1-k%2),tide+.4*(1-k%2)+.4,.55,1)),
            ('shoe',block(-.39,.39,tide,tide+.8,.42,.55))]:
            yield name,m.apply_transform(turn)
    yield 'anchor',block(-.52,.52,tide,tide+.8,-1.1,-1)


def raft(x0,x1,z0,z1):
    for z in range(z0,z1):
        yield 'float',rod((x0,-.56,z+.5),(x1,-.56,z+.5),.45)
    for x in range(x0+1,x1,2):
        yield 'sleeper',block(x-.18,x+.18,-.11,.3,z0,z1)
    for z in range(z0,z1,2):
        yield 'sill',block(x0,x1,.3,.62,z+.8,z+1.2)
    for i in range(4*(x1-x0)):
        x = x0+.25*i
        yield 'board',block(x,x+.247,.62,.8,z0,z1)


def market(high):
    yield from raft(6,74,-10,10)
    # A steep broken-back roof with open gables and crossed finials.
    def height(r):
        return 7+.36*(10-r)+(3.2 if high else 1.8)*max(0,4-r)
    for x in range(10,71,4):
        yield 'tie',block(x-.22,x+.22,6.84,7.2,-9,9)
        for s in (-1,1):
            for r in (4,8):
                z = s*r
                yield 'post',block(x-.2,x+.2,.8,6.84,z-.2,z+.2)
                if r==4:
                    yield 'queen',block(x-.15,x+.15,7.2,height(4)-.2,z-.15,z+.15)
                for d in (-1,1):
                    yield 'brace',rod((x,5,z),(x,6.84,z+d*1.7),.13)
            for a,b in ((10,4),(4,0)):
                yield 'rafter',rod((x,height(a)-.18,s*a),(x,height(b)-.18,s*b),.18)
            if x in (10,70):
                yield 'gold',rod((x,height(4),4*s),(x,height(0)+2,-s),.19)
                for j in range(16):
                    r = (j+.5)/4
                    yield 'fret' if j%2 else 'gold',block(x-.09,x+.09,7.2,height(r)-.34,s*r-.08,s*r+.08)
            elif x<70:
                z = s*6
                yield 'counter',block(x+.35,x+3.65,.8,1.72,z-.8,z+.8)
                for j in range(6):
                    u = x+.65+j*.54
                    yield ('fruit','lime','gold')[(x+j)%3],rod((u,1.72,z),(u,2+.18*sin(j),z),.24)
    yield 'ridge',block(8,72,height(0),height(0)+.48,-.18,.18)
    for s in (-1,1):
        yield 'beam',block(8,72,7.2,7.48,s*8-.17,s*8+.17)
        for j in range(128):
            for i in range(20):
                m = block(8+j*.5,8.5+j*.5,0,.15,i*.5,i*.5+.5)
                _,y,z = m.vertices.T
                y += height(i*.5)+(z-i*.5)*2*(height(i*.5+.5)-height(i*.5))
                if s<0:
                    m.apply_scale([1,1,-1])
                yield 'gold' if j%32 in (0,31) or i==8 else 'kawara',m


def members(tide=0):
    for role,m in raft(-6,6,-84,84):
        yield role,m.apply_translation([0,tide,0])
    for side in range(2):
        mat = rotation_matrix(side*pi,[0,1,0])
        for i in range(-2,3):
            for x in (18,62):
                for role,m in guide(tide):
                    yield role,m.apply_translation([x,0,11.1]).apply_transform(mat).apply_translation([0,0,i*32])
            for role,m in market(i%2==0):
                yield role,m.apply_transform(mat).apply_translation([0,tide,i*32])
