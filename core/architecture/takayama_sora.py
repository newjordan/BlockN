"""Sora — imagined Hida festival, externally hoisted fan dancers. Y up, metres."""
from math import sin, cos
from .akita import rod
from .chichibu import roundwood
from .chichibu_hoshi import chassis, lanterns
from .garan import place
from .nagahama import roof
from .woolhall import block, cut_stock


def cage():
    """Nested box staves; headed draw dogs park within the parent cheek."""
    for i,(role,r,eyes) in enumerate([('case',1.8,[9]),('slide',1.3,[6,9,10.5]),
                                       ('piston',.8,[6.5,10.5])]):
        a = r-.48
        x = [-r,-a,-.21,.21,a,r]
        y = [3+i]+[h+d for h in eyes for d in (-.16,.16)]+[10+i]
        z = [-r,-a,a,r]
        yield role,cut_stock(x,y,z,lambda j,k,l: not (l==1 and 0<j<4 or l==0 and j==2 and k%2))
        if i<2:
            h = eyes[-1]
            yield ('dog' if not i else 'catch'),cut_stock([-.33,-.21,.21,.33],
                [h-.16,h+.16],[-r-.23,-r,-r+.98],lambda j,k,l: not l or j==1)


def dancer(cloth):
    for i in range(32):
        yield 'board',block(-5,5,12,12.4,i/4-4,i/4-3.75)
    for s in (-1,1):
        for x in (-4,4):
            yield 'red',block(x-.19,x+.19,12.4,19.5,3*s-.19,3*s+.19)
            yield 'brace',rod((x,17.5,s*3),(x,19.6,s*4.8),.21)
        yield 'gold',block(-5,5,19.5,19.9,s*3-.24,s*3+.24)
        yield 'ink',block(s*.6-.32,s*.6+.32,12.4,13,-.7,.5)
        yield cloth,rod((s*.75,15.2,0),(s*2.1,15.9,-.3),.83)
        yield 'paper',roundwood(.28,.55,s*2.1,15.7,-.3)
        for j in range(-10,11):
            a = j*.102
            def point(r):
                return (s*2.1+r*sin(a),16+r*cos(a),-.62)
            yield 'gold',rod(point(0),point(1.96),.048)
            yield 'red' if j%4 else 'paper',rod(point(.95),point(1.9),.145)
    for i in range(24):
        yield 'gold' if i in (1,10,11,12) else cloth,roundwood(1.36-.024*i,.125,0,13+.125*i,0)
    yield 'paper',roundwood(.78,1.45,0,16,0)
    for x in (-.31,.31):
        yield 'ink',roundwood(.09,.14,x,16.77,-.71)
    yield 'ink',roundwood(.88,.36,0,17.45,0)
    yield 'ink',roundwood(.38,.71,0,17.81,0)
    for i in range(-9,10):
        yield 'joist',block(i*.5-.11,i*.5+.11,19.9,20.3,-4.8,4.8)
        h = 3.7*(1-abs(i)/12)**1.55-.28
        for z in (-4,0,4):
            yield 'strut',block(i*.5-.1,i*.5+.1,20.3,20.3+h,z-.1,z+.1)
    yield from roof(6,5,20.3,3.7,34,32)


def float_unit(cloth='jade'):
    for role,m in chassis(cloth):
        if role=='stand':
            break
        yield role,m
    for s in (-1,1):
        for x in (-3,3):
            yield 'post',block(x-.4,x+.4,3,8,4*s-.4,4*s+.4)
            yield 'brace',rod((x,6,4*s),(x,7.9,5.8*s),.22)
        for role,m in place(lanterns(cloth),0,0,0 if s<0 else 2):
            yield role,m.apply_translation([0,-5,0])
    yield from cage()
    yield from dancer(cloth)


def members():
    yield 'street',block(-50,50,-.3,0,-10,32)
    for i in range(-3,4):
        yield from place(float_unit(('jade','plum','blue','red')[abs(i)]),14*i,7*abs(i))
