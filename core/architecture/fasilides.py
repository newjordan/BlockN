"""Gondar coronation avenue. Invented demountable timber baldachin, metres Y up."""
from math import pi, sin, cos
from trimesh.transformations import rotation_matrix
from . import gondar
from .garan import place
from .hita import link
from .ujigawa import spindle
from .ayutthaya import bored
from .kigumi import block
from .chichibu import roundwood

STEP = pi/10
R = 11
STATIONS = range(-24,25,6)


def tilt(a):
    return rotation_matrix(a,[1,0,0])


def fan(opening=1):
    """Fold unloaded leaves in separate planes; fit chord locks only fully spread."""
    if not 0 <= opening <= 1:
        raise ValueError('outside spread')
    yield 'axle',spindle(-1.3,1.3,0,0,.062)
    for i in range(-4,5):
        x = i*.212
        yield 'leaf',link(x-.1,.2,R).apply_transform(tilt(i*STEP*opening-pi/2))
    for x in (-1.18,1):
        m = bored(x,.18)
        y = m.vertices[:,1]
        y[y<-.15999] = -.6
        yield 'cheek',m
    if opening == 1:
        for i in range(-4,4):
            x = 1+i%2*.19
            chord = link(x,.18,2*R*sin(STEP/2))
            chord.apply_transform(tilt((i+.5)*STEP))
            yield 'lock',chord.apply_translation([0,R*cos(i*STEP),R*sin(i*STEP)])


def station():
    for role,m in fan():
        yield role,m.apply_translation([0,7,0])
    yield 'capital',block(-1.4,1.4,6,6.4,-.49,.49)
    yield 'post',block(-.43,.43,1,6,-.43,.43)
    yield 'ishi',block(-.75,.75,.6,1,-.75,.75)
    for i in range(12):
        w = .47+.04*(i%3)
        yield ('red','gold','blue')[i%3],block(-w,w,1.2+.39*i,1.35+.39*i,-w,w)


def vault():
    for x in STATIONS:
        yield from place(station(),x,0)
    for i in range(-4,5):
        yield 'key',spindle(-27,27,7+R*cos(i*STEP),R*sin(i*STEP),.062)
    for i in range(-4,4):
        # Faceted roof carried on chord backs; equal mitres along each fold.
        h = R*cos(STEP/2)+.21
        rot = tilt((i+.5)*STEP)
        for u in (-1.37,0,1.37):
            rail = block(-27,27,h-.05,h,u-.09,u+.09)
            yield "batten",rail.apply_transform(rot).apply_translation([0,7,0])
        for j in range(12):
            for k in range(-45,45):
                x = .6*k
                m = block(x,x+.598,h,h+.09,-1,1)
                y,z = m.vertices[:,1:].T
                z[:] = (j-5.5+.496*z)*y*sin(STEP/2)/cos(STEP/2)/6
                color = 'gold' if j in (0,11) else ('red' if (k//5+i)%2 else 'blue')
                yield color+'cloth',m.apply_transform(rot).apply_translation([0,7,0])
    for s in (-1,1):
        z = s*10.68
        for i in range(-90,90):
            x = i*.3
            yield ('linen','red','gold')[i%3],block(x,x+.29,9.4+.12*(i%5),10.47,z-.04,z+.04)


def turret(height):
    for i in range(20):
        rot = rotation_matrix(i*pi/10,[0,1,0])
        def part(w,a,b,r,d):
            return block(-w,w,a,b,r,r+d).apply_transform(rot)
        yield 'post',part(.18,.6,height,3.6,.36)
        for j in range(height//4):
            h = 4*j
            for k in range(11):
                yield 'linen' if k%4 else 'board',part(.56,h+.6+.28*k,h+.87+.28*k,3.46,.14)
            yield 'red',part(.66,h+3.6,h+4,3.96,.36)
        for j in range(30):
            r = 4.92-.16*j
            yield 'kawara',part(r*.16,height+.22*j,height+.22*j+.24,r-.16,.23)
    yield 'gold',roundwood(.19,1.5,0,height+6.6,0)


def members():
    yield from place(gondar.members(),-50,0)
    yield 'court',block(-27,36,0,.6,-21,21)
    yield from vault()
    for s in (-1,1):
        for x,h in [(-19,12),(26,20)]:
            yield from place(turret(h),x,16*s)
        for i in range(162):
            x = -26+i/3
            yield 'board',block(x,x+.33,.6,.71,3*s-2,3*s+2)
        for j in range(5):
            yield 'tread',block(36+.4*j,36.4+.4*j,0,.6-.12*j,5*s-5,5*s+5)
