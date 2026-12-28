"""Rjukan-inspired ravine crossing. Twin stave conduits; Y up, metres."""
from math import pi, tan
from trimesh.transformations import rotation_matrix
from core.architectural_geometry import extrude_profile
from .kigumi import block

SIDES = 24


def sector(points):
    m = extrude_profile(points,2)
    m.vertices[:,2] *= m.vertices[:,1]*tan(pi/SIDES)
    return m


def band(a,b,r,h):
    return sector([(a,r),(b,r),(b,h),(a,h)])


def coupling(travel=0):
    """Two half lengths. Positive travel opens the downstream butt.

    Fixed feather seats tight, sliding feather has 60 mm play either way.
    Both are trapped radially by the rebated outer stave.
    """
    if abs(travel)>.06:
        raise ValueError('feather against stop')
    for s,dx in ((-1,0),(1,travel)):
        def at(x):
            return s*x+dx
        yield 'stave',sector([(at(.1),1.55),(at(3),1.55),(at(3),1.75),
                              (at(.6),1.75),(at(.6),1.67),(at(.4),1.67),
                              (at(.4),1.75),(at(.1),1.75)])
        yield 'feather',band(at(.4),at(.6),1.67,1.86)
    yield 'sleeve',sector([(-1,1.75),(-.6,1.75),(-.6,1.86),(-.4,1.86),
                           (-.4,1.75),(.34,1.75),(.34,1.86),(.66,1.86),
                           (.66,1.75),(1,1.75),(1,2),(-1,2)])
    for x in (-2.4,-1.4,-.8,0,.8,1.4,2.4):
        r = 2 if abs(x)<1 else 1.75
        yield 'hoop',band(x-.055,x+.055,r,r+.06)


def barrel():
    stock = list(coupling())
    for i in range(SIDES):
        turn = rotation_matrix(2*pi*i/SIDES,[1,0,0])
        for role,m in stock:
            yield role,m.copy().apply_transform(turn)


def depth(i):
    return 11-abs(i)*3//4


def bent(i):
    x = i*6
    base = -1-5*depth(i)
    yield 'rock',block(x-3,x+3,-59,base-.6,-12,12)
    yield 'cap',block(x-.38,x+.38,-1,-.5,-7,7)
    for z in range(-6,7,3):
        yield 'ishi',block(x-.65,x+.65,base-.6,base,z-.65,z+.65)
        yield 'mast',block(x-.26,x+.26,base,-1,z-.26,z+.26)
        if i<12:
            yield 'girder',block(x,x+6,-.5,-.16,z-.22,z+.22)
    for j in range(depth(i)):
        y = -6-5*j
        for s in (-1,1):
            a = x+s*.38
            yield 'tie',block(a-.12,a+.12,y,y+.3,-6.6,6.6)
            for k in (-1,1):
                m = block(a-.12,a+.12,y+.3,y+5,-.16,.16)
                m.vertices[:,2] += k*(m.vertices[:,1]-y-.3)*6/4.7
                yield 'raker',m
            if i<12 and j<depth(i+1):
                z = s*6.36
                yield 'ledger',block(x,x+6,y,y+.28,z-.5 if s<0 else z-.1,z+.5 if s>0 else z+.1)
                for k in (-1,1):
                    b = z+s*(.2 if k==1 else .4)
                    m = block(x,x+6,y,y+.3,b-.1,b+.1)
                    m.vertices[:,1] += (3+k*(m.vertices[:,0]-x-3))*4.7/6
                    yield 'brace',m


def members():
    pipe = list(barrel())
    for i in range(-12,13):
        yield from bent(i)
        if i==12:
            break
        x = i*6+3
        for s in (-1,1):
            for role,m in pipe:
                yield role,m.copy().apply_translation([x,2.1,s*3])
            for a in (x-2.85,x+2.85):
                yield 'saddle',block(a-.15,a+.15,0,.35,s*3-.22,s*3+.22)
            z = s*6.65
            for j in range(12):
                a = x-2.75+.5*j
                yield 'picket',block(a-.06,a+.06,0,1.25,z-.06,z+.06)
            yield 'rail',block(x-3,x+3,1.25,1.4,z-.12,z+.12)
        for j in range(30):
            a = x-3+.2*j
            yield 'board',block(a,a+.2,-.16,0,-6.8,6.8)
