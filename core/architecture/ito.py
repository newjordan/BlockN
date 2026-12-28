"""Timber playhouse study: stepped fly loft above the kabuki stage. Y up, metres."""
from math import sin, cos, pi
import trimesh
from . import kabuki
from .kigumi import block, wedged_bent
from .nohgaku import canopy


def pulley(x,z):
    """Fixed round pin, bored drum and flanges between paired oak pendants."""
    def ring(inner,outer,width,dz):
        return trimesh.creation.annulus(inner,outer,width,sections=32).apply_translation([x,19,z+dz])
    yield 'axle',trimesh.creation.cylinder(.065,.72,sections=32).apply_translation([x,19,z])
    yield 'drum',ring(.066,.3,.14,0)
    for sign in (-1,1):
        yield 'flange',ring(.066,.36,.035,.0875*sign)
        c = z+sign*.21
        # A round bearing insert in a square frame: map the outer hoop to its socket.
        bearing = ring(.065,.2,.16,.21*sign)
        for v in bearing.vertices:
            dx,dy = v[0]-x,v[1]-19
            if dx*dx+dy*dy>.02:
                k = .2/max(abs(dx),abs(dy))
                v[0],v[1] = x+k*dx,19+k*dy
        yield 'bearing',bearing
        yield 'pendant',block(x-.2,x+.2,19.2,20.5,c-.08,c+.08)
        yield 'heel',block(x-.2,x+.2,18.7,18.8,c-.08,c+.08)
        for a in (x-.27,x+.2):
            yield 'strap',block(a,a+.07,18.7,20.5,c-.08,c+.08)


def line_set(z,height):
    """Two mirrored purchase lines. Each unit of batten travel pays out one at the weight."""
    if not 9 <= height <= 17:
        raise ValueError('fly travel')
    yield 'flybar',block(-7,7,height-.2,height,z-.1,z+.1)
    for sign in (-1,1):
        for x in (6,9):
            yield from pulley(sign*x,z)
        yield 'cord',block(*sorted((6*sign,9*sign)),19.3,19.34,z-.02,z+.02)
        for x,y in ((5.68,height),(9.32,26-height)):
            yield 'cord',block(sign*x-.02,sign*x+.02,y,19,z-.02,z+.02)
        for x,direction in ((6,-sign),(9,sign)):
            # Quarter of the rope wrapped over the drum.
            for i in range(8):
                arc = block(.3,.34,i,i+1,z-.02,z+.02)
                for v in arc.vertices:
                    r,t = v[0],v[1]*pi/16
                    v[0],v[1] = sign*x+direction*r*cos(t),19+r*sin(t)
                if direction<0:
                    arc.invert()
                yield 'wrap',arc
        for j in range(6):
            y = 26-height-.16*j
            yield 'weight',block(sign*9.32-.21,sign*9.32+.21,y-.16,y,z-.22,z+.22)


def loft():
    for z in range(6,19,4):
        yield from wedged_bent(14,z,0,21.5)
        yield 'beam',block(-14.3,14.3,21.5,22,z-.2,z+.2)
        for x in range(-12,13,3):
            yield 'strut',block(x-.15,x+.15,22,22.5+(12-abs(x))*.36,z-.15,z+.15)
    for x in range(-12,13,3):
        y = 22.5+(12-abs(x))*.36
        yield 'keta',block(x-.16,x+.16,y,y+.32,2,20)
    yield from canopy(15,20,2,21.74,.36)
    for x in (-9,-6,6,9):
        # Cross-ties at 20.85; the longitudinal carriers hang beneath them.
        yield 'carrier',block(x-.28,x+.28,20.5,20.85,4,18.2)
    for i in range(12):
        yield from line_set(5+i,9+i*.7)
    for sign in (-1,1):
        for j in range(48):
            z = 4+.3*j
            yield 'siding',block(14.26*sign-.06,14.26*sign+.06,11.24,21.74,z,z+.3)
        z = 18.26 if sign>0 else 3.94
        for j in range(-35,35):
            a = .4*j
            wall = block(a,a+.4,0 if sign>0 else 16.96,27.14,z-.06,z+.06)
            mask = wall.vertices[:,1]>27
            wall.vertices[mask,1] -= abs(wall.vertices[mask,0])*.36
            if sign<0:
                wall.vertices[~mask,1] -= abs(wall.vertices[~mask,0])*.36
            yield 'plaster',wall
            for k in range(14):
                y = 17.3+.31*k
                yield 'louver',block(a,a+.4,y,y+.07,z+sign*.14-.08,z+sign*.14+.08)
            yield 'mullion',block(a,a+.055,17.2,21.6,z+sign*.25-.03,z+sign*.25+.03)


def members(angle=.3,rise=.85):
    for role,m in kabuki.members(angle,rise):
        if role in ('keta','taruki','kawara','ridge','fascia') and m.bounds[0,1]>10:
            if m.bounds[0,2]>=3.88:
                continue
            m.vertices[:,2] = m.vertices[:,2].clip(max=3.88)
        if role in ('hashira','nuki','kusabi','beam','strut','plaster') and m.bounds[0,2]>4:
            continue
        yield role,m
    yield from loft()
