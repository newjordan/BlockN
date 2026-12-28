"""Onomichi pilgrimage stair. Three suspended bonshō above the inland sea, Y up."""
import numpy as np
from .garan import place, slope
from .kigumi import block, solid, sori, mitesaki
from .woolhall import cut_stock


def comb():
    """Five alternating fingers; two flush hardwood dogs driven before decking."""
    xs = [-3,-.9,-.55,-.35,.35,.55,.9,3]
    ys = np.linspace(-1,0,6)
    zs = [-.32,-.11,.11,.32]
    for side,role in enumerate(('cedar','cypress')):
        def keep(i,j,k):
            if i in (0,6):
                return i==6*side
            return j%2==side and not (k==1 and i in (2,4))
        yield role,cut_stock(xs,ys,zs,keep)
    for x in (-.45,.45):
        yield 'dog',block(x-.1,x+.1,-1,0,-.11,.11)


def bell():
    # Cast concentric courses, swollen sound bow and closed shoulder.
    profile = [(1,2.4),(1.28,2.46),(1.36,2.65),(1.19,2.8),(1.15,3),
               (1,6),(.97,6.2),(.72,6.55),(.23,6.8)]
    for i in range(48):
        for j,((r,y),(s,h)) in enumerate(zip(profile,profile[1:])):
            def point(a,b,c):
                t = (i+c)*np.pi/24
                radius = (s if b else r)-.15*(1-a)
                return radius*np.cos(t),h if b else y,radius*np.sin(t)
            yield 'bronze' if j not in (1,4) else 'patina',solid([
                point(a,b,c) for a in range(2) for b in range(2) for c in range(2)])
    yield 'boss',block(-.24,.24,6.8,8,-.24,.24)
    yield 'hanger',block(-5,5,8,8.8,-.38,.38)
    yield 'striker',block(-.18,.18,2.9,3.26,-5,-1.24)
    for z in (-4.6,-1.6):
        yield 'rope',block(-.05,.05,3.26,8.8,z-.05,z+.05)


def gallery(depth):
    for i in range(56):
        x = i/4-7
        yield 'board',block(x,x+.248,-.2,0,-7,7)
    for z in range(-6,7,3):
        yield 'joist',block(-7,7,-.8,-.2,z-.25,z+.25)
    for x in (-5,0,5):
        yield 'sill',block(x-.36,x+.36,-1.4,-.8,-7,7)
        for z in (-5,0,5):
            yield 'pile',block(x-.42,x+.42,-depth,-1.4,z-.42,z+.42)
            if x or z:
                top = 8 if not z else 8.8
                yield 'red',block(x-.4,x+.4,0,top,z-.4,z+.4)
                yield from mitesaki(x,8.8,z,1 if z>=0 else -1)
        for a,b in ((-4.6,-.4),(.4,4.6)):
            yield 'tie',block(x-.28,x+.28,8.4,8.8,a,b)
    for z in (-2.6,2.6):
        for a,b in ((-4.72,-.28),(.28,4.72)):
            yield 'binder',block(a,b,8.4,8.8,z-.22,z+.22)
    yield from bell()
    for turn in range(4):
        def balcony():
            for i in range(-16,17):
                x = i*.4
                if turn!=3 or abs(i)>7:
                    yield 'red',block(x-.07,x+.07,0,1.12,-6.55,-6.41)
            for a,b in ([(-6.55,-3),(3,6.55)] if turn==3 else [(-6.55,6.55)]):
                yield 'rail',block(a,b,1.12,1.3,-6.6,-6.36)
        yield from place(balcony(),0,0,turn)
    yield from sori(8,8,5,4,10.3,22)
    yield 'drum',block(-3,3,13.94,14.3,-3,3)
    for x in (-2.6,2.6):
        for z in (-2.6,2.6):
            yield 'prop',block(x-.2,x+.2,9.32,13.94,z-.2,z+.2)
        yield 'carry',block(x-.24,x+.24,8.8,9.32,-3,3)
    for x in (-2.6,2.6):
        for z in (-2.6,2.6):
            yield 'red',block(x-.24,x+.24,14.3,17,z-.24,z+.24)
            yield from mitesaki(x,17,z,1 if z>0 else -1)
    for turn in range(4):
        for i in range(23):
            x = (i-11)*.195
            yield from place([('renji',block(x-.055,x+.055,14.3,17,-2.68,-2.52))],0,0,turn)
    yield from sori(5.6,5.6,5.35,6,18.4,22)
    yield 'spire',block(-.25,.25,24.4,28,-.25,.25)
    for i in range(9):
        w = 1-i*.09
        yield 'gold',block(-w,w,24.7+i*.32,24.84+i*.32,-w,w)


def station(depth,turn):
    for z in range(-2,3):
        yield from place(comb(),0,z)
        for x in (-2.5,2.5):
            yield 'pier',block(x-.3,x+.3,-depth,-1,z-.32,z+.32)
    for i in range(24):
        x = i/4-3
        yield 'board',block(x,x+.248,0,.2,-3,3)
    for i in range(60):
        z = -23+i/3
        y = (i-59)*.2
        yield 'tread',block(-2,2,y,y+.2,z,z+1/3)
        for x in (-1.88,1.88):
            if i%3==0:
                yield 'red',block(x-.07,x+.07,y+.2,y+1.4,z+.04,z+.18)
    for x in (-1.88,1.88):
        yield slope('rail',x-.1,x+.1,-23,-3,lambda x,z:.6*(z+3)+1.54,.18)
    for x in (-1.7,0,1.7):
        yield slope('string',x-.14,x+.14,-23,-3,lambda x,z:.6*(z+3)-.5,.5)
        for i in range(5):
            z = -22+4*i
            base = -depth+min(int((z+23)/6.5)-2,0)*4
            m = block(x-.17,x+.17,base,0,z-.16,z+.16)
            top = m.vertices[:,1]==0
            m.vertices[top,1] = .6*(m.vertices[top,2]+3)-.5
            yield 'stilt',m
    for role,m in place(gallery(depth+.2),10 if not turn else -10,0,turn):
        yield role,m.apply_translation([0,.2,0])


def members():
    for i in range(3):
        y,z = 12*(i+1),26*i
        for role,m in station(16,2*(i%2)):
            yield role,m.apply_translation([0,y,z])
        for j in range(4):
            a = z-23+6.5*j
            yield 'hill',block(-3,3,-14,y-16+min(j-2,0)*4,a,a+6.5)
        for sign in (-1,1):
            yield 'hill',block(*sorted((sign*3,sign*19)),-14,y-16,z-19,z+7)
