"""Osaka-inspired tidal fortress. Indexed sluices below the patrol galleries."""
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from . import osaka, renritsu
from .kigumi import block
from .timberwright import through_bent


PITCH = .5
RADIUS = 16*PITCH/(2*np.pi)
AXIS = .3+RADIUS


def drive(teeth=0):
    """Sixteen radial staves butt around a square arbor; dog retains front face."""
    _, shaft, _ = through_bent(1,0,-.82,.82,-.46,post_width=.42,depth=.42,rise=.18,tongue=.14)
    shaft.vertices[:] = shaft.vertices[:,[0,2,1]]*[1,-1,1]-[.79,0,0]
    stock = [('arbor',shaft),('dog',block(-.56,.56,-.07,.07,-.46,-.28)),
             ('stop',block(-.34,.34,-.34,.34,.28,.45))]
    for i in range(16):
        points = []
        for offset,r in [(-.5,None),(-.5,1.17),(-.2,1.17),(-.15,1.37),
                         (.15,1.37),(.2,1.17),(.5,1.17),(.5,None)]:
            a = (i+offset)*np.pi/8
            v = np.array([np.cos(a),np.sin(a)])
            points.append(v*(r or .21/max(abs(v))))
            # The square socket changes face at each diagonal.
        if i%4==2:
            points.append(.21*np.sign(points[-1]))
        stock.append(('cog',extrude_profile(points,.56)))
    turn = trimesh.transformations.rotation_matrix(-teeth*np.pi/8,[0,0,1])
    for role,m in stock:
        yield role,m.apply_transform(turn).apply_translation([AXIS,3.5,0])
    for s in (-1,1):
        stub = trimesh.creation.cylinder(radius=.2,height=.68,sections=32)
        yield 'journal',stub.apply_translation([AXIS,3.5,s*1.16])
        yield 'bearing',block(AXIS-.38,AXIS+.38,-4,3.3,s*1.14-.25,s*1.14+.25)


def lock(teeth):
    if teeth not in range(5):
        raise ValueError('Use zero to four whole pitches')
    lift = teeth*PITCH
    yield from drive(teeth)
    yield 'rack',block(-.28,.18,lift,lift+6,-.23,.23)
    for i in range(12):
        y = lift+.25+i*PITCH
        yield 'lug',block(.18,.40,y-.088,y+.088,-.23,.23)
    for j in range(16):
        y = lift-4+j*.25
        yield 'leaf',block(-5,5,y,y+.25,-.25,.25)
    for s in (-1,1):
        for x in (-4.8,4.8):
            yield 'guide',block(x-.2,x+.2,-4,6.6,s*.47-.2,s*.47+.2)
        for x in range(-4,5,2):
            yield 'strap',block(x-.11,x+.11,lift-4,lift,s*.31-.06,s*.31+.06)
    for x in (-5.4,5.4):
        yield 'capstanPost',block(x-.4,x+.4,-4,9,-1,1)
    yield 'lintel',block(-5.8,5.8,9,9.54,-1,1)
    for i in range(32):
        x = -6+i*.375
        for s in (-1,1):
            tile = block(x,x+.375,9.94,10.1,s*.8-.8,s*.8+.8)
            tile.vertices[:,1] -= .4*abs(tile.vertices[:,2])
            yield "kawara",tile
    yield "ridge",block(-6,6,10.1,10.4,-.15,.15)
    yield "purlin",block(-5.8,5.8,9.54,9.94,-.06,.06)
    for s in (-1,1):
        yield 'rackGuide',block(-.6,.6,5.4,5.8,s*.36-.12,s*.36+.12)
        yield 'hanger',block(-.6,.6,5.8,9,s*.36-.12,s*.36+.12)


def members(*, west=0, east=4):
    yield from renritsu.placed(osaka.members(),0,36)
    for s,n in [(-1,west),(1,east)]:
        yield from renritsu.placed(lock(n),6*s,0)
        yield from renritsu.placed(renritsu.turret(s,False,3),22.2*s,4)
        yield 'bank',block(s*25-14,s*25+14,-4,0,-8,16)
    yield "mullion",block(-.2,.2,-4,9,-1,1)
    yield 'bank',block(-41,41,-4,0,16,56)
    yield 'river',block(-11,11,-4.4,-4,-20,16)
    yield from renritsu.placed(renritsu.watari(32,32),-16,4)
    for x in (-13,0,13):
        for z in (2.45,5.55):
            yield 'pier',block(x-.68,x+.68,-4 if not x else 0,6,z-.6,z+.6)
    for z in (2.45,5.55):
        yield 'girder',block(-16,16,6,6.6,z-.32,z+.32)
