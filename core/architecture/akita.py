"""Akita Kantō-inspired festival avenue; monumental stationary racks, not hand poles.
Metres, Y up. Cross-bound extension shown straight, no elastic simulation.
"""
from math import cos, sin, pi
import trimesh
from .garan import place
from .kigumi import block, solid
from .stave import _round_stock as rod


def winding(hand):
    """Three turns of flat binding, opposite hands stacked radially."""
    verts, faces = [], []
    for i in range(49):
        angle = hand*i*pi/8
        for dr,dy in ((0,0),(.018,0),(.018,.075),(0,.075)):
            r = .23+(.018 if hand<0 else 0)+dr
            verts.append((r*cos(angle),-.6+i*1.125/48+dy,r*sin(angle)))
        if i:
            for j in range(4):
                a,b = 4*i+j,4*i+(j+1)%4
                faces.extend([(a,b,b-4),(a,b-4,a-4)])
    faces.extend([(0,1,2),(0,2,3),(192,194,193),(192,195,194)])
    m = trimesh.Trimesh(verts,faces,process=False)
    if m.volume<0:
        m.invert()
    return m


def socket(height):
    yield 'culm',rod((0,-height,0),(0,0,0),.16)
    yield 'extension',rod((0,0,0),(0,14,0),.16)
    yield 'sleeve',trimesh.creation.annulus(.16,.23,sections=16,
                                           segment=[(0,-.7,0),(0,.7,0)])
    for hand in (-1,1):
        yield 'over' if hand<0 else 'under',winding(hand)
        yield 'stop',trimesh.creation.annulus(.16,.27,sections=16,
            segment=[(0,hand*.7,0),(0,hand*.81,0)])


def rack(h,field):
    yield 'foot',block(-1,1,0,.55,-1,1)
    for role,m in socket(h-.55):
        yield role,m.apply_translation([0,h,0])
    for side in (-1,1):
        yield 'brace',rod((0,.55,.86*side),(0,4,.16*side),.09)
    yield from lanterns(h, field)


def lanterns(h, field):
    for j in range(8):
        y = h+2.5+1.52*j
        pitch = 1.48-.07*j
        yield 'branch',rod((-2.8*pitch,y,-.24),(2.8*pitch,y,-.24),.08)
        for sign in (-1,1):
            yield 'guy',rod((0,y+1.18,-.16),(sign*2.7*pitch,y,-.24),.023)
        for k in range(6):
            x = (k-2.5)*pitch
            def spindle(a,b,r):
                return rod((x,y-b,-.24),(x,y-a,-.24),r)
            yield 'cord',spindle(.08,.28,.024)
            yield 'rim',spindle(.28,.36,.26)
            yield field if (k+j)%3 else 'cream',spindle(.36,1.18,.39)
            for a in (.47,.99):
                yield 'rib',spindle(a,a+.028,.401)
            yield 'rim',spindle(1.18,1.26,.26)
            yield 'seal',rod((x,y-.75,-.61),(x,y-.75,-.65),.17)
    yield 'paper',block(-.11,.11,h+14,h+14.1,-1.2,.16)
    for j in range(5):
        yield 'paper',block(-.08,.08,h+13.6-.32*j,h+14-.32*j,-1.2+.16*(j%2),-1+.16*(j%2))


def gallery():
    for i in range(17):
        x = -36+4.5*i
        for z in (-3,3):
            yield 'pillar',block(x-.23,x+.23,0,7,z-.23,z+.23)
            for j in range(3):
                w = .4+j*.27
                yield 'nuki',block(x-w,x+w,7+.32*j,7.32+.32*j,z-w,z+w)
        yield 'tie',block(x-.25,x+.25,7.96,8.4,-3.8,3.8)
        yield 'king',block(x-.18,x+.18,8.4,11,-.18,.18)
    yield 'ridge',block(-39,39,11,11.36,-.21,.21)
    for side in (-1,1):
        for i in range(130):
            x = -39+.6*i
            yield 'rafter',rod((x+.3,11,0),(x+.3,7.1,side*6),.11)
            for j in range(30):
                z = j*.2 if side>0 else -(j+1)*.2
                yield 'kawara',solid([(u,11.13-.65*abs(v)+t,v)
                    for u in (x,x+.6) for t in (0,.12) for v in (z,z+.2)])
    for j in range(10):
        z = -2.5+j*.5
        for x in range(-35,36,5):
            yield 'leg',block(x-.1,x+.1,0,.25+j*.32,z,z+.4)
        yield 'tread',block(-36,36,.25+j*.32,.38+j*.32,z,z+.5)


def members():
    yield 'ground',block(-41,41,-1,-.2,-26,26)
    for j in range(130):
        yield 'board',block(-41,41,-.2,0,-26+.4*j,-25.6+.4*j)
    for side in (-1,1):
        yield from place(gallery(),0,19*side,0 if side>0 else 2)
    for i in range(-3,4):
        for j in range(-1,2):
            yield from place(rack(19-2*abs(i)-5*abs(j),('amber','red','amber')[j+1]),10*i,9*j)
