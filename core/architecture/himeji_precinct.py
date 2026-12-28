"""Himeji-inspired spiral ascent. The linked keep's court is datum zero."""
from math import cos, sin, pi

from . import jokamachi, masugata, renritsu
from .garan import place
from .kigumi import block
from .tenshukaku import hull


def lift(stock, dy):
    for role, mesh in stock:
        yield role, mesh.apply_translation((0, dy, 0))


def enclosure(w, e, s, n, side, axis, scale=1):
    """Wall runs measured clockwise from south. Leave the gate pads clear."""
    for i, (x, z, length) in enumerate(((w,s,e-w),(e,s,n-s),(e,n,e-w),(w,n,n-s))):
        runs = [(.32,length-.32)] if i%2 else [(0,length)]
        if i == side:
            center = (axis-w, axis-s, e-axis, n-axis)[i]
            gap = 3.42*scale
            runs = [(runs[0][0],center-gap),(center+gap,runs[0][1])]
            yield from place(place(jokamachi.yaguramon(),center,0,scale=scale),x,z,i)
        for a,b in runs:
            yield from place(place(masugata.loopholes(b-a),a,0),x,z,i)


def rise():
    # Cheeks retain the fill beneath each 400 mm going.
    for i in range(25):
        for x,r,extra in ((-3,3,0),(-3.6,-3,.65),(3,3.6,.65)):
            yield 'cheek' if extra else 'flight', block(x,r,0,.2*(i+1)+extra,.4*i,.4*i+.4)


def grounds():
    yield 'earth', block(-48,78,-14,-10,-52,76)
    yield 'grass', block(-35,65,-10,-5,-36,70)
    yield 'court', block(-19,60,-5,0,-31,55)
    for a,b,c,d in ((-72,102,-76,-52),(-72,102,76,100),(-72,-48,-52,76),(78,102,-52,76)):
        yield 'bed', block(a,b,-14,-13.6,c,d)
        yield 'water', block(a,b,-12.42,-12.4,c,d)
    yield from lift(place(masugata.moat_bridge(),46,-10),-10)
    yield from lift(enclosure(-47,77,-48,75,0,46,1.55),-10)
    # Nishi-no-maru: enter from west after traversing the entire south front.
    yield from lift(place(rise(),-45,30,3),-10)
    yield from lift(enclosure(-31,64,-35,69,3,30),-5)
    yield from lift(place(rise(),20,65,2),-5)
    # Enter from north and turn around the east flank of the linked keep.
    yield from enclosure(-18,59,-30,51,2,20)


def jewel(x,y,z,r,thickness):
    return hull([(x+r*cos(i*pi/8),y+r*sin(i*pi/8),d)
                 for i in range(16) for d in (z-thickness,z)])


def crest(z,y,curved):
    """Applied bronze scrolls, a pendant and a horned oni at the barge apex."""
    peak = y+(1.65 if curved else 2.15)
    for side in (-1,1):
        for i in range(1,17):
            t = i/17
            h = (1.65*(1+cos(pi*t))/2 if curved else 2.15*(1-t))
            yield 'stud', jewel(side*3.3*t,y+h-.04,z-.25,.047,.045)
        for i in range(24):
            a = i*pi/12
            r = .35-.01*i
            yield 'gilt', jewel(side*(.59+r*cos(a)),y+.51+r*sin(a),z,.067,.07)
        yield 'oni', hull([(side*x,peak+h,d) for x,h in ((.1,.14),(.48,.57),(.29,.02))
                            for d in (z-.45,z-.32)])
    yield 'oni', jewel(0,peak,z-.32,.32,.15)
    for s in (-1,1):
        yield 'gilt', jewel(.135*s,peak+.04,z-.47,.065,.04)
    yield 'pendant', block(-.1,.1,y+.31,peak-.12,z-.23,z)
    yield 'gilt', jewel(0,y+.35,z-.23,.19,.07)


def fish(side):
    # Successive elliptical stations turn from a heavy head into a forked tail.
    rings = []
    for x,h,r in ((3.85,0,.22),(3.85,.32,.4),(4.04,.63,.33),(4.32,.95,.19),(4.37,1.21,.12)):
        rings.append([(side*(x+r*cos(i*pi/6)),31.3+h,.8*r*sin(i*pi/6)) for i in range(12)])
    for a,b in zip(rings,rings[1:]):
        yield 'shachi', hull(a+b)
    for s in (-1,1):
        yield 'shachi', hull([p for p in rings[-1] if s*(side*p[0]-4.37)>-1e-8]+[(side*(4.37+s*.47),33,d) for d in (-.075,.075)])
        yield 'eye', jewel(side*3.72,31.62,s*.29+.04,.09,.08)


def members():
    yield from grounds()
    for role,mesh in renritsu.members():
        if role != 'shachi':
            yield role,mesh
    for s in (-1,1):
        yield from fish(s)
    yield from crest(-10,11.22,False)
    yield from crest(-8,19.22,True)
    for x,z,levels in ((40,0,3),(0,36,3),(40,36,2)):
        yield from place(crest(-7.7,6.78+4*levels,levels==2),x,z)
