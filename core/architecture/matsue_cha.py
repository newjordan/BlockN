"""Nine tea islands on Lake Shinji. Speculative Matsue palace; Y up, metres."""
from math import pi
from trimesh.transformations import rotation_matrix
from core.architectural_geometry import extrude_profile
from .akita import rod
from .kigumi import block

GRID = tuple(1.8*i for i in range(-4,5))


def turn(k):
    return rotation_matrix(k*pi/2,[0,1,0])


def lattice():
    # One continuous timber per line. Lower housings allow 40 mm each
    # side for opposed folding wedges; upper housings fit the lower web.
    for upper in (False,True):
        w = .1 if upper else .14
        y = 0 if upper else .32
        edge = [(-8.1,y)]
        for x in GRID:
            edge.extend([(x-w,y),(x-w,.16),(x+w,.16),(x+w,y)])
        beam = extrude_profile(edge+[(8.1,y),(8.1,.32-y),(-8.1,.32-y)],.2)
        for z in GRID:
            m = beam.copy().apply_translation([0,0,z])
            yield ('joist' if upper else 'bearer'),m.apply_transform(turn(int(upper)))
    for x in GRID:
        for z in GRID:
            for sign in (-1,1):
                for outer in (False,True):
                    key = block(.12 if outer else .1,.14 if outer else .12,.16,.32,-.1,.1)
                    u,v,t = key.vertices.T
                    u[u==.12] += t[u==.12]*.1
                    yield ('kusabi' if outer else 'counter'),key.apply_transform(turn(1+sign)).apply_translation([x,0,z])


def cassette(lift=0):
    if not 0 <= lift <= 1:
        raise ValueError('outside service stroke')
    y = .32+lift
    yield 'tray',block(-.898,.898,y,y+.06,-.898,.898)
    for a in (-.898,0):
        yield 'rush',block(-.898,.898,y+.06,y+.12,a+.04,a+.858)
        for b in (a,a+.858):
            yield 'heri',block(-.898,.898,y+.06,y+.12,b,b+.04)


def roof(radius,h,neck):
    for k in range(4):
        for i in range(32):
            for j in range(12):
                m = block(0,1,0,.14,0,1)
                x,y,z = m.vertices.T
                u,t = (x+i)/16-1,(j+1-z)/12
                z[:] = radius+(neck-radius)*t
                x[:] = z*u
                y += h+5*t*t+1.32*u**6*(1-t)**3
                yield ('gold' if i in (0,31) or j==0 else 'kawara'),m.apply_transform(turn(k))
        for i in range(-8,9):
            u = i/8
            for a,b in ((0,.33),(.33,.66),(.66,1)):
                ends = []
                for t in (a,b):
                    r = radius+(neck-radius)*t
                    ends.append((u*r,h+5*t*t+1.32*u**6*(1-t)**3-.22,r))
                yield 'rafter',rod(*ends,.13).apply_transform(turn(k))


def island(levels,lift):
    yield from lattice()
    for x in GRID[::2]:
        for z in GRID[::2]:
            yield 'pile',rod((x,-4,z),(x,0,z),.32)
    for i,x in enumerate(GRID[:-1]):
        for j,z in enumerate(GRID[:-1]):
            for role,m in cassette(lift if i==j==4 else 0):
                yield role,m.apply_transform(turn((i+j)%2)).apply_translation([x+.9,0,z+.9])
    for k in range(4):
        for i in range(4):
            yield 'board',block(-8.1,7.2,.32,.44,7.2+.225*i,7.425+.225*i).apply_transform(turn(k))
        for x in (-5.4,5.4):
            yield 'paper',block(x-1.6,x+1.6,.44,5.6,7.17,7.23).apply_transform(turn(k))
            for j in range(-4,5):
                yield 'renji',block(x+.39*j-.03,x+.39*j+.03,.44,5.6,7.11,7.17).apply_transform(turn(k))
            for j in range(10):
                yield 'renji',block(x-1.6,x+1.6,.5+.55*j,.55+.55*j,7.07,7.11).apply_transform(turn(k))
        yield 'lacquer',block(-2,2,.44,.76,3,4).apply_transform(turn(k))
        for i in range(-2,3):
            yield 'bowl',rod((i*.73,.76,3.5),(i*.73,.97,3.5),.2).apply_transform(turn(k))
    for n in range(levels):
        r,h = 7.2-1.8*n,7+6*n
        last = n==levels-1
        for k in range(4):
            for i in range(-2,2):
                x = i*r/2
                yield 'post',block(x-.17,x+.17,.44 if not n else h-7,h-1,r-.17,r+.17).apply_transform(turn(k))
                for j in range(3):
                    w = .32+.22*j
                    yield 'bracket',block(x-w,x+w,h-1+j*.25,h-.75+j*.25,r-.24,r+.24).apply_transform(turn(k))
            yield 'ring',block(-r-.18,r-.18,h-.25,h,r-.18,r+.18).apply_transform(turn(k))
            if not last:
                yield "transom",block(-r,r,h-1.8,h-1.4,r-.17,r+.17).apply_transform(turn(k))
                yield 'tie',block(-r-.17,r+.17,h-1.4,h-1,r-2,r-1.6).apply_transform(turn(k))
        yield from roof(r+2.2,h,.18 if last else r-2.2)
    yield 'gold',rod((0,h+4.6,0),(0,h+8,0),.26)


def gallery():
    yield 'deck',block(-2.7,2.7,0,.44,8.1,33.9)
    for s in (-1,1):
        x = 2.4*s
        for i in range(7):
            z = 9+4*i
            yield 'pile',rod((x,-4,z),(x,0,z),.23)
            yield 'post',block(x-.12,x+.12,.44,4,z-.12,z+.12)
        yield 'rail',block(x-.08,x+.08,1.4,1.55,8.1,33.9)
        yield 'ring',block(x-.14,x+.14,4,4.24,8.1,33.9)
        for j in range(52):
            for i in range(8):
                m = block(i*.4,i*.4+.4,0,.12,8+j*.5,8.5+j*.5)
                u,v,_ = m.vertices.T
                v += 5.44-.5*u
                yield 'kawara',m.apply_transform(turn(1-s)).apply_translation([0,0,42 if s<0 else 0])


def members(lift=0):
    for i in range(-1,2):
        for j in range(-1,2):
            offset = [42*i,0,42*j]
            for role,m in island(4-abs(i)-abs(j),lift if not (i or j) else 0):
                yield role,m.apply_translation(offset)
            for k,coord in enumerate((j,i)):
                if coord<1:
                    for role,m in gallery():
                        yield role,m.apply_transform(turn(k)).apply_translation(offset)
