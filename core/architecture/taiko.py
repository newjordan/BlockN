"""Drum mountain: two watch keeps above a winding radial stair. Y up, metres."""
from math import cos, sin, pi
import trimesh
from .bonsho import rod
from .garan import place
from .kigumi import block
from .renritsu import turret
from .uto import bored


def cradle():
    # Each end of the bearer passes through a standard; a vertical key
    # bears against its outer face. Fuse the two half meshes at x=0.
    halves = []
    for s in (-1, 1):
        leg = bored(-.06,.06,-.135,.1525,-.23,.23,0)
        leg.vertices[:] = leg.vertices*[4,4,1]+[1.6*s,.54,0]
        yield 'standard',leg
        a,b = sorted((0,2.18*s))
        half = bored(a,b,-.16,.16,-.16,.16,1.88*s)
        half.update_faces(~(half.triangles[:,:,0]==0).all(axis=1))
        half.vertices[:] = half.vertices[:,[0,2,1]]*[1,-1,1]+[0,.54,0]
        halves.append(half)
        yield 'dog',block(1.88*s-.04,1.88*s+.04,.21,.88,-.04,.04)
    beam = trimesh.util.concatenate(halves)
    beam.merge_vertices()
    yield 'bearer',beam


def drum():
    yield 'shell',trimesh.creation.annulus(.94,1.04,1.52,sections=64).apply_translation([0,1.92,0])
    for s in (-1,1):
        yield from place(cradle(),0,.82*s)
        yield 'rim',trimesh.creation.annulus(1.04,1.22,.12,sections=64).apply_translation([0,1.92,.82*s])
        yield 'hide',rod([0,1.92,.76*s],[0,1.92,.84*s],1.04)
    # One continuous zigzag, staggered half a station at the far head.
    def eye(i):
        t = i*pi/24
        return [1.15*cos(t),1.92+1.15*sin(t),.76*(-1)**i]
    for i in range(48):
        yield 'lace',rod(eye(i),eye(i+1),.027)
        x,y,z = eye(i)
        yield 'boss',rod([x,y,z],[x,y,z*1.21],.052)


def point(r,t,y):
    return [r*sin(t),y,r*cos(t)]


def casing():
    """Radial ashlar interrupted by the buried tails and summit landing."""
    for j in range(128):
        a,b = j*pi/64,(j+1)*pi/64
        sockets = [((i+1)*18/192-.43,(i+1)*18/192-.14) for i in range(j,192,128)]
        if 64<=j<72:
            sockets.append((17.6,18))
        low = -.43
        for bottom,top in sockets+[(18,18)]:
            while low < bottom-1e-8:
                high = min(bottom,low+.75)
                m = block(8.45,9,low,high,0,1)
                m.vertices[:] = [point(x,b if z<.5 else a,u) for x,u,z in m.vertices]
                yield 'ishi',m
                low = high
            low = max(low,top)


def ascent():
    for i in range(192):
        a,b = i*pi/64,(i+1)*pi/64
        h = (i+1)*18/192
        for role,r,R,y in [('tread',9,12,h-.14),('needle',8.45,12,h-.43)]:
            m = block(r,R,y,y+(.14 if role=='tread' else .29),0,1)
            # increasing angle runs toward +X, radial axis toward +Z
            m.vertices[:] = [point(x,b if z<.5 else a,u) for x,u,z in m.vertices]
            yield role,m
        yield 'rail',rod(point(11.84,a,h+1),point(11.84,b,h+1+18/192),.075)
        yield 'picket',rod(point(11.84,(a+b)/2,h),point(11.84,(a+b)/2,h+1.05),.055)
    for i in range(8):
        a,b = (192+i)*pi/64,(193+i)*pi/64
        m = block(8.45,12,17.6,18,0,1)
        m.vertices[:] = [point(x,b if z<.5 else a,u) for x,u,z in m.vertices]
        yield 'landing',m


def members():
    yield from ascent()
    yield from casing()
    for i in range(24):
        yield 'ishi',trimesh.creation.cylinder(radius=8.45, sections=128, segment=[[0,.75*i,0],[0,.75*(i+1),0]])
    for s in (-1,1):
        for j in range(11):
            w = 8.4+.25*j
            yield 'rock',block(22*s-w,22*s+w,10-j,11-j,-w,w)
        for stock,y in ((turret(s,False,5),11),(drum(),18)):
            for role,m in stock:
                yield role,m.apply_translation([22*s,y,0])
        for j in range(12):
            a,b = sorted((8.8*s,15.8*s))
            yield 'walk',block(a,b,17.86,18,-1.5+j*.25,-1.25+j*.25)
        for z in (-1.35,1.35):
            yield 'girder',block(a,b,17.42,17.86,z-.14,z+.14)
            yield 'rail',block(a,b,19,19.13,z-.07,z+.07)
            for i in range(10):
                x = a+.35+i*.7
                yield 'picket',block(x-.06,x+.06,18,19,z-.06,z+.06)
