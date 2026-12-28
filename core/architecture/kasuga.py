"""Kasuga-inspired forest court; four gable entries face south (-Z)."""
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .garan import gallery, place
from .kigumi import block
from .sumiyoshi import honden


def lantern():
    # Drop over the nuki before closing the loop with a shouldered crossbar.
    hook = extrude_profile([(-.26,2.83),(-.26,3.27),(.26,3.27),(.26,2.83),
                            (.20,2.83),(.20,3.21),(-.20,3.21),(-.20,2.83)],.09)
    yield 'hook',hook
    yield 'lock',block(-.2,.2,2.89,2.95,-.045,.045)
    yield 'crown',block(-.28,.28,2.79,2.83,-.08,.08)
    # Folded copper skirt; box tapers to the flat bearing beneath the saddle.
    roof = block(-.39,.39,2.62,2.79,-.39,.39)
    top = roof.vertices[:,1]>2.7
    roof.vertices[top,0] *= .28/.39
    roof.vertices[top,2] *= .08/.39
    yield 'patina',roof
    yield 'light',block(-.23,.23,2.08,2.62,-.23,.23)
    for turn in range(4):
        bars = [('bronze',block(-.27,-.23,2.08,2.62,.23,.27))]
        for i in range(-2,3):
            bars.append(('bronze',block(i*.09-.01,i*.09+.01,2.08,2.62,.23,.25)))
        for h in (2.13,2.53):
            bars.append(('gold',block(-.23,.23,h,h+.03,.25,.27)))
        yield from place(bars,0,0,turn)
    yield 'patina',block(-.31,.31,2.01,2.08,-.31,.31)
    yield 'gold',block(-.08,.08,1.91,2.01,-.08,.08)


def cloister():
    for turn,(x,z) in enumerate(((0,-40),(40,0),(0,40),(-40,0))):
        for a,b in ([(-40,-4),(4,40)] if not turn else [(-40,40)]):
            yield from place(gallery(a,b),x,z,turn)
            for u in range(a+2,b,4):
                for side in (-1,1):
                    yield from place(place(lantern(),u,side*.96),x,z,turn)


def porch():
    for z in (-13,-9):
        for x in (-2.6,2.6):
            if z==-13:
                yield 'pad',block(x-.45,x+.45,0,.4,z-.45,z+.45)
            yield 'hashira',block(x-.2,x+.2,.4 if z==-13 else 2,6.3,z-.2,z+.2)
        yield 'lintel',block(-3.4,3.4,6.3,6.66,z-.2,z+.2)
        yield 'king',block(-.18,.18,6.66,8.22,z-.18,z+.18)
    for x in (-2.6,0,2.6):
        h = 8.22-.6*abs(x)
        yield 'purlin',block(x-.15,x+.15,h,h+.3,-14,-8.2)
    for s in (-1,1):
        for i in range(24):
            z = -14+i*.24
            for role,y,t,w in [('taruki',8.52,.18,.12),('bark',8.7,.31,.24)]:
                m = block(*sorted((0,s*3.6)),y,y+t,z,z+w)
                m.vertices[:,1] -= .6*abs(m.vertices[:,0])
                yield role,m
    yield 'ridge',block(-.21,.21,9.01,9.28,-14,-8.24)


def cedars():
    for i in range(37):
        x,z = ((i-9)*5,47+2*(i%2)) if i<19 else ((-1)**i*47,42-8*((i-19)//2))
        h = 14+5*np.sin(i*7)
        yield 'trunk',block(x-.46,x+.46,0,h,z-.46,z+.46)
        for j in range(4):
            y = h-6+j*2.5
            cone = trimesh.creation.cone(radius=3.4-.49*j,height=6,sections=9)
            cone.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
            yield ('pine','needle')[j%2],cone.apply_translation([x,y,z])


def members():
    yield from cedars()
    yield from cloister()
    for i in range(4):
        x,z = 17*i-25.5,5*i-5
        yield from place(honden(),x,z)
        yield from place(porch(),x,z)
        yield 'path',block(x-2,x+2,-.2,0,-31,z-13)
    yield 'path',block(-28,28,-.2,0,-35,-31)
    yield 'path',block(-3,3,-.2,0,-46,-35)
