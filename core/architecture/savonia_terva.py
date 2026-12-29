"""Savonia Terva — imagined tar exchange on five lake piers. Metres, Y up."""
from math import pi, sin, cos
import trimesh
from .kigumi import block
from .woolhall import cut_stock, brace


def skew(m):
    # Only the two inner grid planes move: preserve square end faces.
    v = m.vertices
    sel = abs(v[:,2]) < .1
    v[sel,2] += .07*v[sel,0]
    return m


def trestle(draw=0):
    """A single skew oak spline traverses both housed spruce cogs."""
    ys = [-.24,-.16,-.08,0]
    zs = [-.3,-.065,.065,.3]
    yield 'capbeam',skew(cut_stock([-1.7,-.98,-.66,.66,.98,1.7],[-.54,*ys],zs,
        lambda i,j,k: j==0 or (i%2==0 and not (j==2 and k==1))))
    for x in (-.82,.82):
        yield 'skid',skew(cut_stock([x-.22,x-.16,x+.16,x+.22],[*ys,.28],[-2,*zs,2],
            lambda i,j,k: j==3 or (i==1 and 1<=k<=3 and not (j==1 and k==2))))
        yield 'leg',block(x-.19,x+.19,-1.6,-.54,-.22,.22)
    yield 'spline',skew(block(-1.88,1.88,-.16,-.08,-.065,.065)).apply_translation(
        [draw,0,.07*draw])


def sector(a,b,r,R,z,Z):
    m = block(0,1,r,R,z,Z)
    for p in m.vertices:
        t = b if p[0] else a
        p[:2] = p[1]*cos(t),p[1]*sin(t)
    m.invert()
    return m


def barrel(distance=0):
    # Two iron tyres, not the belly, bear on the rails.
    turn = trimesh.transformations.rotation_matrix(distance/.96,[1,0,0])
    for role,x,w,r in [('tun',0,2.16,.9),('tyre',-.82,.24,.96),('tyre',.82,.24,.96)]:
        if role=='tun':
            m = trimesh.creation.cylinder(r,w,sections=32)
        else:
            m = trimesh.creation.annulus(.9,r,height=w,sections=32)
        m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
        yield role,m.apply_transform(turn).apply_translation([x,1.24,distance])
    yield 'bung',block(1.08,1.15,.5,.64,-.07,.07).apply_transform(turn).apply_translation([0,1.24,distance])


def wharf(n,h):
    joint = list(trestle())
    length = 4*n
    for x in range(-12,13,2):
        yield "joist", block(x-.18,x+.18,-2.04,-1.82,0,length)
    for j in range(n+1):
        z = 4*j
        for x in range(-12,13,4):
            yield 'pile',block(x-.31,x+.31,-4,-2.35,z-.31,z+.31)
        yield 'bearer',block(-13,13,-2.35,-2.04,z-.35,z+.35)
        for s in (-1,1):
            x = s*11.6
            yield 'mast',block(x-.35,x+.35,-1.6,h-.55,z-.35,z+.35)
            yield 'knee',brace(x,h-5,z,-4*s,4.45)
            if j<n:
                for k in range(1,9):
                    a = z+.4*k
                    yield 'slat',block(x-.1,x+.1,1,h-1,a+.04,a+.19)
                for y in (.7,h-1):
                    yield 'rail',block(x-.2,x+.2,y,y+.3,z+.35,z+3.65)
        yield 'tie',block(-12,12,h-.55,h,z-.26,z+.26)
        for i in range(32):
            yield 'rib',sector(i*pi/32,(i+1)*pi/32,11.2,12,z-.24,z+.24).apply_translation([0,h,0])
        if j==n:
            continue
        for x in (-8,-4,0,4,8):
            for role,m in joint:
                yield role,m.copy().apply_translation([x,0,z+2])
            if (j+x//4)%3:
                for role,m in barrel(.36*((j+x//4)%4-1)):
                    yield role,m.apply_translation([x,0,z+2])
        for k in range(16):
            a = z+k*.25
            yield 'board',block(-13,13,-1.82,-1.6,a,a+.25)
    for i in range(32):
        a,b = i*pi/32,(i+1)*pi/32
        yield 'stringer',sector(a,b,12,12.27,-1,length+1).apply_translation([0,h,0])
        for j in range(2*n+1):
            z = j*2-1
            for k in range(3):
                yield 'copper' if i in (7,15,16,24) else 'shake',sector(
                    a+(b-a)*k/3,a+(b-a)*(k+1)/3,12.27,12.44,z,z+1.99).apply_translation([0,h,0])


def members():
    for i in range(-2,3):
        for role,m in wharf(24-4*abs(i),19-4*abs(i)):
            yield role,m.apply_translation([29*i,0,0])
    for z in range(-10,0):
        yield "joist",block(-71,71,-2.04,-1.82,z,z+.33)
    for j in range(40):
        z = -.25*j
        yield 'board',block(-71,71,-1.82,-1.6,z-.25,z)
    for x in range(-70,71,4):
        yield 'bearer',block(x-.3,x+.3,-2.35,-2.04,-10,-.35)
        for z in (-9,-5,-1):
            yield 'pile',block(x-.31,x+.31,-4,-2.35,z-.31,z+.31)
