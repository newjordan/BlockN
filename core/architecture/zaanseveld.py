"""Zaan basin triptych. Interpretive direct-phase crank study, not a gear simulation."""
from math import cos, sin, tau
from .garan import place
from .kigumi import block
from .stave import _pierced, _round_stock as rod
from .zaan import rotor, tower


def shoe(y):
    """Vertical square race with a driven 1:10 wear gib on its outer cheek."""
    shell = _pierced([(1.6,-.46),(2.6,-.46),(2.6,.46),(1.6,.46)],
                     [(1.82,-.22),(2.4,-.22),(2.4,.22),(1.82,.22)],-.35,.7)
    shell.apply_transform([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]])
    gib = block(2.2,2.4,-.54,.54,-.22,.22)
    for role,m in [('shoe',shell),('gib',gib)]:
        v = m.vertices
        outer = v[:,0]==2.4
        v[outer,0] += .1*v[outer,1]
        yield role,m.apply_translation([0,y,0])


def gang(angle):
    x,y = .65*cos(angle),7+.65*sin(angle)
    yield 'yoke',_pierced([(-1.6,y-.44),(1.6,y-.44),(1.6,y+.44),(-1.6,y+.44)],
                          [(-1,y-.18),(1,y-.18),(1,y+.18),(-1,y+.18)],-.27,.54)
    yield 'journal',rod([x,y,-.34],[x,y,.34],.18)
    for s in (-1,1):
        yield 'web',rod([0,7,s*.56],[x,y,s*.56],.22)
        for a,b in [(0,7),(x,y)]:
            yield 'boss',rod([a,b,s*.34],[a,b,s*.78],.22)
        yield 'shaft',rod([0,7,s*.78],[0,7,s*2],.18)
        yield 'race',block(2.01*s-.19,2.01*s+.19,1.2,9,-.22,.22)
        for level in (y,y-4.6):
            for role,m in shoe(level):
                yield role,m.apply_scale([s,1,1])
        yield 'stile',block(1.45*s-.15,1.45*s+.15,y-4.3,y-.44,-.19,.19)
    yield 'foot',block(-1.6,1.6,y-4.9,y-4.3,-.24,.24)
    for j in range(-7,8):
        a = j*.16
        yield 'blade',block(a-.014,a+.014,y-4.3,y-.44,-.12,.12)
        for k in range(38):
            h = y-4.26+k*.1
            tooth = block(a-.014,a+.014,h,h+.048,-.2,-.12)
            tooth.vertices[:,1] += .48*(tooth.vertices[:,2]+.12)
            yield 'tooth',tooth


def mill(angle):
    yield from tower()
    yield from rotor(angle)
    yield 'spindle',rod([0,7,5.45],[0,30,3.5],.22)
    for y,z in [(7,5.45),(30,3.5)]:
        yield 'wheel',rod([0,y,z-.22],[0,y,z+.22],1.24)
    for i in (-1,0,1):
        yield from place(gang(angle+i*tau/3),0,4*i)
        yield 'lintel',block(-7,7,9,9.6,4*i-.32,4*i+.32)
    for s in (-1,1):
        for i in range(-8,9,2):
            x = s*7
            yield 'pile',rod([x,-1,i],[x,9,i],.32)
            yield 'brace',rod([x,6.4,i],[s*4.5,9,i],.17)
        yield 'tie',block(x-.36,x+.36,9,9.6,-8.5,8.5)
        for j in range(32):
            h = 1.2+j*.24
            for a,b in [(-8,-5),(-3,-1),(1,3),(5,8)] if 3<h<6 else [(-8,8)]:
                yield 'green',block(x-.08+s*.4,x+.08+s*.4,h,h+.235,a,b)
        for i in range(-6,7,3):
            yield 'post',block(i-.2,i+.2,1.2,9,s*8-.2,s*8+.2)
        yield 'lintel',block(-7,7,9,9.6,s*8-.32,s*8+.32)
    for j in range(60):
        x = -9+j*.3
        yield 'board',block(x,x+.298,.94,1.2,-9,9)
        yield 'deck',block(x,x+.298,9.6,10,-9,9)
    for z in range(-8,9,2):
        yield 'sill',block(-9,9,.32,.94,z-.28,z+.28)


def members(angle=.56):
    yield 'canal',block(-70,70,-1,0,-34,35)
    for i in (-1,0,1):
        x,z = i*43,12*abs(i)
        yield from place(mill(angle+i*.41),x,z)
        for j in range(12):
            a = x-5.5+j
            yield 'log',rod([a,.14,z-29],[a,.14,z-15+j%3],.45)
        for k in range(14):
            a = x+7+k*.32
            yield 'board',block(a,a+.315,.68,.94,z+9,27)
        for b in range(z+10,28,3):
            yield 'tie',block(x+7,x+11.5,.42,.68,b-.14,b+.14)
            for a in (x+7,x+11.5):
                yield 'pile',rod([a,-1,b],[a,1.5,b],.16)
    for i in range(360):
        a = -54+.3*i
        yield 'board',block(a,a+.297,.68,.94,27,32)
    for z in (28,31):
        yield 'tie',block(-54,54,.34,.68,z-.22,z+.22)
        for x in range(-54,55,3):
            yield 'pile',rod([x,-1,z],[x,.34,z],.2)
