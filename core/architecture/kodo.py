"""Kōdō: incense sanctuary between twin helical vent towers. Y up, metres."""
from math import cos, sin, pi, radians
import trimesh
from trimesh.transformations import rotation_matrix
from . import rinzoden, koro, manto
from .kaidanin import fan
from .kigumi import block
from .kyozo import turn
from .uto import bored
from .yumedono import sector, drum


def blade():
    # Bench coordinates: Z along axle. Square drive, removable transverse key.
    for s in (-1,1):
        a,b = sorted((s*.09,s*.42))
        yield 'leaf',block(a,b,-.035,.035,-1.46,1.46)
    yield 'hub',block(-.09,.09,-.09,.09,-1.46,1.46)
    for z in (-1.64,1.46):
        yield 'journal',trimesh.creation.cylinder(.079,.18,sections=16).apply_translation([0,0,z+.09])
    drive = bored(1.64,1.96,-.08,.08,-.08,.08,1.82)
    yield 'drive',drive.apply_transform(rotation_matrix(-pi/2,[0,1,0]))
    yield 'drivekey',block(-.16,.16,-.04,.04,1.78,1.86)
    yield 'crank',bored(-.08,.21,-.065,.065,1.64,1.78,0).apply_scale([2,2,1])
    yield 'pin',trimesh.creation.cylinder(.05,.12,sections=16).apply_translation([.34,0,1.84])
    yield 'capnut',trimesh.creation.cylinder(.078,.035,sections=16).apply_translation([.34,0,1.9175])


def register(angle):
    if not 0 <= angle <= 90:
        raise ValueError('quarter-turn register')
    t = radians(angle)
    rot = rotation_matrix(t,[0,0,1])
    for i in (-1,0,1):
        for role,m in blade():
            yield role,m.apply_transform(rot).apply_translation([0,i*.9,0])
        for z in (-1.64,1.46):
            yield 'bearing',bored(-.14,.14,-.225,.225,z,z+.18,0).apply_scale([2,2,1]).apply_translation([0,i*.9,0])
    rod = manto.link().apply_scale(.6).apply_transform(rotation_matrix(pi/2,[0,0,1]))
    yield 'rod',rod.apply_translation([.34*cos(t),.34*sin(t),1.84])


def face(index,angle):
    for level in range(10):
        h = 3.6*level
        yield 'ring',sector(5.15,5.85,h,h+.45)
        yield 'lintel',sector(5.15,5.85,h+3.15,h+3.6)
        for role,m in turn(register(angle),pi/2):
            yield role,m.apply_translation([0,h+1.8,-5.5])
    # Three complete circuits. Right edge of facet i meets left of i-1.
    for lap in range(3):
        for j in range(10):
            n = 80*lap+10*((-index)%8)+j
            y = .15*(n+1)
            u = j/5-1
            yield 'tread',sector(6.3,7.85,y-.15,y,u,u+.2)
            if n>1:
                yield "needle",sector(6.3,7.8,y-.32,y-.15,u+.07,u+.13)
                yield "stilt",sector(6.31,6.48,max(0,y-12),y-.32,u+.07,u+.13)
            elif n==1:
                yield "shoe",sector(6.3,7.85,0,.15,u,u+.2)
            yield 'baluster',sector(7.68,7.78,y,y+1,u+.08,u+.12)
            rail = sector(7.65,7.81,y+1,y+1.12,u,u+.2)
            v = rail.vertices
            v[:,1] += .75*(-v[:,0]/v[:,2]/rinzoden.SPLAY-u-.1)
            yield 'rail',rail
    yield 'crown',sector(5.15,6.5,36,36.4)
    yield "brace",sector(1,8,36.4,36.65,-.2,.2)
    for r in (1,3,5,7):
        y = 36.4+6*((9-r)/8)**2
        yield "prop",sector(r-.12,r+.12,36.65,y,-.2,.2)
        yield 'purlin',sector(r-.14,r+.14,y-.2,y)
    yield from fan(1,9,36.4,6,12,24,'kawara')
    yield 'vent',sector(.8,1,42.4,43)


def members(angle=48):
    for j in range(6):
        yield 'ishi',block(j-48,48-j,-10+j*1.5,-8.5+j*1.5,-28+j,26-j)
    for i in range(8):
        yield from turn(rinzoden.gallery(),i*pi/4)
        for role,m in koro.censer(33):
            yield from turn([(role,m.apply_translation([0,18.24,-4]))],i*pi/4)
    yield "dais",drum(14,-1,-.12)
    yield "altar",drum(5.6,-.12,.1)
    yield 'boss',drum(.78,18.35,18.85)
    yield 'spire',drum(.78,18.85,30)
    for s in (-1,1):
        for i in range(8):
            for role,m in turn(face(i,angle),i*pi/4):
                yield role,m.apply_translation([30*s,-1,-4])
        for role,m in koro.censer(41):
            yield role,m.apply_translation([30*s,11.55,-4])
        yield 'yokebeam',block(30*s-5.2,30*s+5.2,11.76,12.11,-4.2,-3.8)
