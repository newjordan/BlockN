"""Golden lotus mandala, imagined Hiraizumi sanctuary. Metres, Y up."""
from math import cos, sin, pi, tan
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block


def turn(a):
    return rotation_matrix(a,[0,1,0])


def screen(fold):
    """Five alternating bored drums. Right leaf swings toward the viewer."""
    if not 0 <= fold <= pi/2:
        raise ValueError('beyond quarter turn')
    yield 'pin',rod((0,0,0),(0,5.4,0),.078)
    for i in range(5):
        y = .2+i
        a = fold if i%2 else pi
        drum = trimesh.creation.annulus(.08,.2,.99,sections=16,
                                       segment=[[0,y,0],[0,y+.99,0]])
        yield ('fixed' if i%2==0 else 'swing'),drum.apply_transform(turn(a+pi/16))
        arm = block(.2*cos(pi/16),.34,y,y+.99,-.038,.038)
        yield 'strap',arm.apply_transform(turn(a))
    for a in (pi,fold):
        yield 'stile',block(.34,.46,.1,5.3,-.09,.09).apply_transform(turn(a))
        for j in range(24):
            h = .1+j*5.2/24
            w = 1.22*sin(pi*(j+.5)/24)**.72
            yield 'jade',block(.46,1.68,h,h+5.2/24,-.052,.052).apply_transform(turn(a))
            yield 'gold',block(.46,.46+w,h,h+5.2/24,.052,.088).apply_transform(turn(a))
            yield 'ruby',block(.46,.46+w,h,h+5.2/24,-.088,-.052).apply_transform(turn(a))


def hip(radius,base,throat=.16):
    # Four ruled surfaces contracting to a sixteen metre ridge.
    for face in range(4):
        long = face%2
        n = 64 if long else 32
        for j in range(n):
            for i in range(16):
                m = block(0,1,0,.17,0,1)
                x,y,z = m.vertices.T
                u = 2*(j+x)/n-1
                t = (i+1-z)/16
                r = radius*(1-t)+throat*t
                x[:] = u*(r+8*long)
                z[:] = r+8*(1-long)
                y += base+5*t*t+1.15*u**6*(1-t)**3
                yield ('gold' if j%8==0 or i==0 else 'kawara'),m.apply_transform(turn(face*pi/2)).apply_translation([0,0,50])
    if throat < 1:
        yield 'gold',block(-.18,.18,base+5,base+5.48,41,59)


def hall(index):
    yield 'deck',block(-10,10,0,2,32,68)
    yield 'walk',block(-3,3,0,2,16,32)
    for i in range(12):
        yield 'tread',block(-4,4,0,2-i/6,68+i*.35,68.35+i*.35)
    for s in (-1,1):
        for x,h in ((8*s,10),(4*s,16)):
            outer = abs(x)==8
            for z in (range(34,67,4) if outer else range(38,63,4)):
                yield 'post',rod((x,2,z),(x,h-1,z),.31)
                for k in range(3):
                    w = .56+.38*k
                    y = h-1+k/3
                    yield 'gold' if k==1 else 'bracket',block(x-w,x+w,y,y+1/3,z-.38,z+.38)
                if 42 <= z <= 58:
                    def seat(i):
                        t = i/8
                        r = 10.6-6.2*t if outer else 7-6.84*t
                        return (s*r,h+5*t*t-.14,z)
                    for i in range(8):
                        yield 'rafter',rod(seat(i),seat(i+1),.14)
                if abs(x)==8 and z<66:
                    for role,m in screen((index+(z-34)//4)%5*pi/10):
                        yield role,m.apply_transform(turn(s*pi/2)).apply_translation([x,2,z+2])
            yield 'beam',block(x-.28,x+.28,h,h+.47,34 if outer else 37,66 if outer else 63)
            if abs(x)==8:
                yield 'lintel',block(x-.22,x+.22,7.4,7.83,34,66)
    for z in range(34,67,4):
        yield 'tie',block(-9,9,8.2,8.7,z-.24,z+.24)
        if 38 <= z <= 62:
            yield 'tie',block(-5,5,14.2,14.7,z-.24,z+.24)
    yield from hip(10.6,10,4.4)
    yield from hip(7,16)


def members():
    yield 'deck',rod((0,0,0),(0,2,0),17)
    yield 'post',rod((0,2,0),(0,56,0),1)
    for k in range(5):
        h,r = 2+9*k,19-2*k
        yield 'floor',rod((0,h,0),(0,h+.5,0),r-3)
        for j in range(36):
            a = j*pi/18
            x,z = (r-4)*sin(a),(r-4)*cos(a)
            yield 'post',rod((x,h+.5,z),(x,h+8,z),.34)
            yield 'tie',rod((x,h+8,z),(0,h+8,0),.31)
            yield 'rafter',rod((x,h+8,z),(0,h+13,0),.22)
            for i in range(15):
                m = block(0,1,0,.2,0,1)
                u,y,v = m.vertices.T
                t = (i+1-v)/15
                v[:] = (r*(1-t)+t)*cos(pi/36)
                u[:] = (2*u-1)*v*tan(pi/36)
                y += h+8+5*t*t
                yield 'gold' if not i or j%4==0 else 'jade',m.apply_transform(turn(a))
    for k in range(11):
        yield 'gold',rod((0,51+k*.48,0),(0,51.23+k*.48,0),2.5-.15*k)
    for i in range(9):
        mat = turn(i*2*pi/9)
        for role,m in hall(i):
            yield role,m.apply_transform(mat)
