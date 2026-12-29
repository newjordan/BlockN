"""Chichibu Seri — speculative night kabuki wagons, metres Y up."""
import numpy as np
from core.architectural_geometry import extrude_profile
from . import renritsu
from .garan import place
from .inuyama_tobi import color, oval
from .kigumi import block
from .yamahoko import chassis, float_frame

SITES = [(20+13*j,-37+abs(j)*2) for j in range(-4,5)]
WAYS = (-2.,-.75,.75,2.)


def slide(flare=.08):
    # Two interfaces, each undercut into the stock below it.
    w = .12+flare
    seam = [(-.34,0),(-.12,0),(-w,-.2),(w,-.2),(.12,0),(.34,0)]
    bottom = [(-.34,0),(.34,0)]
    for j,role in enumerate(('way','shuttle','tongue')):
        top = [(-.34,0),(.34,0)] if j==2 else seam
        poly = bottom+[(x,y+.4) for x,y in reversed(top)]
        yield role,extrude_profile(poly,10).apply_translation([0,4.16+.4*j,0])
        bottom = seam


def rails(level):
    for x in WAYS:
        role,m = list(slide())[level]
        yield role,m.apply_translation([x,0,0])


def curtain(s):
    for j in range(18):
        x = s*(j+.5)*.15
        z = -5.8+.04*(j%2)
        yield ('ink','jade','scarlet')[j%3],block(x-.075,x+.075,5.46,10.55,z,z+.04)
        yield 'gilt',block(x-.075,x+.075,5.6,5.72,z-.02,z)


def apron(i):
    yield from rails(2)
    for j in range(40):
        z = -5+.25*j
        yield 'board',block(-2.55,2.55,5.36,5.52,z,z+.25)
    for j in range(-8,9):
        x = .29*j
        yield 'socket',block(x-.09,x+.09,5.52,5.62,-5,-4.78)
        yield oval('lantern',[x,5.79,-4.89],[.12,.17,.12])
    # White mask, red kumadori, spread sleeves and a fan of gold rays.
    for s in (-1,1):
        x = s*.54
        yield 'silk',block(x-.3,x+.3,5.52,5.78,-3.5,-2.62)
        yield 'indigo',block(x-.32,x+.32,5.78,6.92,-3.38,-2.62)
        yield color(i),block(*sorted((s*.64,s*1.85)),6.89,8.11,-3.37,-2.63)
        yield oval('face',[s*1.97,7.88,-3],[.22,.21,.21])
        yield oval('ink',[s*.19,8.69,-3.49],[.093,.048,.04])
        for j in range(5):
            yield oval('scarlet',[s*(.18+.051*j),8.54+.04*j,-3.47+.028*j],[.042,.062,.04])
    yield color(i),block(-.64,.64,7.21,8.15,-3.48,-2.52)
    yield 'gilt',block(-.64,.64,6.92,7.21,-3.51,-2.49)
    yield oval('face',[0,8.71,-3],[.55,.62,.53])
    yield oval('ink',[0,9.13,-2.93],[.69,.43,.58])
    for a in np.linspace(-1.15,1.15,17):
        ray = block(-.046,.046,.36,1.48,-.05,.05)
        c,b = np.cos(a),np.sin(a)
        ray.vertices[:,:2] = ray.vertices[:,:2]@[[c,b],[-b,c]]
        yield 'gilt',ray.apply_translation([0,8.78,-2.55])


def groups(i):
    yield curtain(-1)
    yield curtain(1)
    yield rails(1)
    yield apron(i)


def moving():
    for i,(x,z) in enumerate(SITES):
        for group in groups(i):
            yield from place(group,x,z)


def tower(i):
    yield from place(chassis(),0,0,scale=2)
    yield from rails(0)
    for s in (-1,1):
        x = 2.91*s
        for z in (-4,0,4):
            yield 'pillar',block(x-.21,x+.21,4.16,10.55,z-.21,z+.21)
        yield 'girder',block(x-.23,x+.23,10.55,11,-5.4,5.4)
        for j in range(10):
            y = 4.6+j*.6
            yield 'gilt',block(x-.23,x+.23,y,y+.09,-4.23,-3.77)
            yield "rack",block(*sorted((x,x+s*1.1)),y-.03,y+.03,-4.26,-4.21)
            for k in range(3):
                yield oval('lantern',[x+s*.43*k,y,-4.5],[.21,.29,.27])
        yield 'lintel',block(-5.55,5.55,10.55,11,*sorted((s*5.4,s*5.94)))
    for role,m in place(float_frame(color(i)),0,0,scale=2):
        if m.bounds[0,1]>=4.15999:
            yield role,m.apply_translation([0,6.84,0])


def members():
    yield from renritsu.members()
    yield 'street',block(-40,80,-.3,0,-54,-16)
    for i,(x,z) in enumerate(SITES):
        yield from place(tower(i),x,z)
    yield from moving()
