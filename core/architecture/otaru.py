"""Otaru-inspired herring station; conjectural high drying lofts, metres Y up."""
from math import cos, pi, tan
import trimesh
from .garan import place, slope
from .kigumi import block, wedged_bent


def sector(a,b,lo,hi,angle):
    """One eighth of an octagonal annulus. Radii measured to flats."""
    m = block(-1,1,a,b,0,1)
    x,y,z = m.vertices.T
    z[:] = lo(y)+(hi(y)-lo(y))*z
    x *= z*tan(pi/8)
    return m.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,1,0]))


def drum():
    shaft = trimesh.creation.cylinder(.32/cos(pi/8),2,sections=8)
    shaft.apply_transform(trimesh.transformations.rotation_matrix(pi/8,[0,0,1]))
    yield 'axle',shaft.apply_transform([[1,0,0,0],[0,0,1,1],[0,-1,0,0],[0,0,0,1]])
    # Drive all eight expanding liners down before fitting the sweep bars.
    for i in range(8):
        angle = i*pi/4
        def seat(y):
            return .36+.08*y
        yield 'kusabi',sector(.2,1.8,lambda y:.32,seat,angle)
        yield 'stave',sector(.2,1.8,seat,lambda y:.75,angle)
        for h in (.2,1.2):
            yield 'lip',sector(h,h+.16,lambda y:.75,lambda y:1.,angle)
        if not i%2:
            yield 'sweep',block(-.094,.094,1.43,1.63,.75,3.6).apply_transform(
                trimesh.transformations.rotation_matrix(angle,[0,1,0]))


def net(x,z):
    # Two layers of bias cord, clipped to a 3 x 4 metre hanging frame.
    yield 'rod',block(x-1.6,x+1.6,9,9.14,z-.08,z+.08)
    for s in (-1,1):
        for i in range(-15,20):
            c = i*.2+.1
            a,b = max(0,-c), min(3,4-c)
            m = block(a,b,c-.016,c+.016,0,.032)
            u,v,w = m.vertices.T
            v += 5+u
            if s<0:
                u[:] = 3-u
                m.invert()
            yield 'cord',m.apply_translation([x-1.5,0,z+(s-1)*.016])


def loft(extra):
    h = 11+extra
    for z in range(-16,17,4):
        yield from wedged_bent(8,z,.3,h)
        for s in (-1,1):
            yield 'ishi',block(s*8-.48,s*8+.48,0,.3,z-.48,z+.48)
            yield 'post',block(s*3-.2,s*3+.2,0,h-.65,z-.2,z+.2)
            yield 'king',block(s*2-.18,s*2+.18,h-.29,h+7,z-.18,z+.18)
            yield 'joist',block(*sorted((.3*s,8*s)),4.3,4.6,z-.12,z+.12)
            for r in (3.4,6.6):
                yield 'hanger',block(s*r-.08,s*r+.08,9.2,h-.65,z-.08,z+.08)
        yield 'yoke',block(-2.3,2.3,h+6.7,h+7,z-.15,z+.15)
    for s in (-1,1):
        yield 'purlin',block(s*8-.15,s*8+.15,h-.29,h-.2,-18,18)
        yield 'purlin',block(s*2-.16,s*2+.16,h+7,h+7.1,-18,18)
        for j in range(27):
            x = s*3-2.7+j*.2
            yield 'board',block(x,x+.196,4.6,4.74,-16,16)
        for i in range(8):
            z = -14+4*i
            for j in range(16):
                a = z-1.8+j*.225
                yield 'siding',block(s*8-.08,s*8+.08,0,6,a,a+.222)
                yield 'renji',block(s*8-.07,s*8+.07,6,h-.65,a,a+.09)
        for i in range(6):
            net_z = s*(2+2.4*i)
            for x in (-5,5):
                yield from net(x,net_z)
        yield 'rail',block(s*3.4-.09,s*3.4+.09,9,9.2,-16,16)
        yield 'rail',block(s*6.6-.09,s*6.6+.09,9,9.2,-16,16)
        for j in range(64):
            x = -8+j*.25
            if abs(x+.125)>2:
                yield 'siding',block(x,x+.245,0,6,s*16+.21,s*16+.33)
            yield 'plaster',block(x,x+.245,6,h+5-.65*abs(x+.125),s*16+.21,s*16+.33)
        for j in range(200):
            z = -17+j*.17
            yield 'louvre',block(s*2-.06,s*2+.06,h+3.7,h+7,z,z+.075)
        for inner,outer,top,rows in [(2,9.5,h+5,28),(0,3,h+8.4,12)]:
            def elevation(x,z):
                return top-.65*s*x
            for i in range(73):
                z = -18+i*.5
                yield slope('rafter',*sorted((inner*s,outer*s)),z-.07,z+.07,elevation,.27)
            for i in range(rows):
                a,b = [s*(inner+(outer-inner)*k/rows) for k in (i,i+1)]
                for j in range(72):
                    z = -18+j*.5
                    yield slope('kawara',min(a,b),max(a,b),z,z+.498,lambda x,z:elevation(x,z)+.27,.1)
    yield 'ridge',block(-.18,.18,h+8.7,h+9,-18.5,18.5)
    for x in (-.26,.18):
        yield slope("stringer",x,x+.08,8.79,15,lambda x,z:(15-z)*4.74/6.48-.14,.2)
    for i in range(24):
        z = 15-i*.27
        y = (i+1)*4.74/24
        yield 'tread',block(-.35,.35,y-.14,y,z,z+.27)


def members():
    for x in (-21,0,21):
        yield from place(loft(4 if not x else 0),x,0)
        for dx in (-5,5):
            yield from place(drum(),x+dx,24)
            for j in range(40):
                a = x+dx-4+j*.2
                yield 'board',block(a,a+.198,-.2,0,20,28)
