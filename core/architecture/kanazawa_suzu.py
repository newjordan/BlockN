"""Kanazawa Suzu — speculative yukitsuri bell garden. Metres, Y up.
Rigid stays swing in radial planes; a programmed wave, not a wind model.
"""
from math import cos, sin, tau
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock
from .kigumi import wedged_bent

SITES = [(x,z) for z in (-22,0,22) for x in (-22,0,22)]
COUNT = 32


def crown(p=.08):
    """Two C cheeks seated in a mast rebate. Cross pins pierce all three."""
    xs = [-1,-.4,-.28,0,.28,.4,1]
    ys = [0,18-p,18+p,19]
    zs = [-1,-.4,-.28,-.15-p,-.15+p,.15-p,.15+p,.28,.4,1]
    yield 'mast',cut_stock(xs[1:-1],[.6,17.5,18-p,18+p,18.5,19],zs[1:-1],
        lambda i,j,k:j in (0,4) or i in (1,2) and 1<=k<=5 and not(j==2 and k in (2,4)))
    for side in range(2):
        yield ('west','east')[side],cut_stock(xs[3*side:3*side+4],[17.5,*ys[1:3],18.5],zs,
            lambda i,j,k:not (i==2*(1-side) and 2<=k<=6 or j==1 and k in (3,5)))
    for z in (-.15,.15):
        yield 'key',block(-1.22,1.22,18-p,18+p,z-p,z+p)


def pivot(x,z,i):
    a = tau*i/COUNT
    return [x+1.52*cos(a),17.65,z+1.52*sin(a)]


def pendulum():
    # Vertical stock inclined outwards about its suspension point by the caller.
    yield 'cord',block(-.038,.038,-13,0,-.038,.038)
    for j in range(1,13):
        yield 'knot',block(-.065,.065,-j-.06,-j+.06,-.065,.065)
    for j,(w,role) in enumerate([(.19,'gold'),(.29,'red'),(.34,'lamp'),(.34,'lamp'),(.39,'gold'),(.12,'red')]):
        yield role,block(-w,w,-13-.18*(j+1),-13-.18*j,-w,w)


def island():
    yield 'ishi',block(-2,2,-.5,.6,-2,2)
    yield from crown()
    for i in range(COUNT):
        turn = rotation_matrix(-tau*i/COUNT,[0,1,0])
        a = tau*i/COUNT
        root = 1/max(abs(cos(a)),abs(sin(a)))
        yield 'nuki',block(root,1.65,17.65,17.83,-.07,.07).apply_transform(turn)
        for role,m in pendulum():
            m.apply_transform(rotation_matrix(.46,[0,0,1]))
            yield role,m.apply_transform(turn).apply_translation(pivot(0,0,i))
        for j in range(6):
            r = .4+j*.7
            h = 2.2+.36*j+.52*sin(i*.59)
            for role,y,w,d in [('sill',h-.75,.1,.8),('pine',h,.45,.51),('snow',h+.51,.43,.17)]:
                yield role,block(r,r+.81,y,y+d,-w,w).apply_transform(turn)


def gallery():
    for z in range(-32,33,4):
        yield from wedged_bent(3,z,1,7)
        for x in (-3,3):
            yield 'ishi',block(x-.52,x+.52,-.6,.85,z-.52,z+.52)
        yield 'sill',block(-3.6,3.6,.85,1,z-.26,z+.26)
        yield 'nuki',block(-4,4,7,7.4,z-.22,z+.22)
        for x in range(-3,4):
            yield 'shinbashira',block(x-.15,x+.15,7.4,10-.64*abs(x),z-.15,z+.15)
    for x in range(-3,4):
        h = 10-.64*abs(x)
        yield 'sill',block(x-.16,x+.16,h,h+.24,-34,34)
    for j in range(-68,68):
        z = j*.5
        yield 'board',block(-2.8,2.8,1,1.14,z,z+.5)
        for s in (-1,1):
            yield 'renji',block(2.7*s-.06,2.7*s+.06,1.14,2.3,z,z+.09)
            yield 'red',block(2.7*s-.12,2.7*s+.12,2.3,2.45,z,z+.5)
            for k in range(10):
                x = s*(k+.5)*.5
                for role,y,d in [('kawara',0,.19),('snow',.19,.13),('tread',-.24,.24)]:
                    if y<0 and j%2:
                        continue
                    m = block(x-.25,x+.25,y,y+d,z,z+(.5 if y>=0 else .16))
                    for v in m.vertices:
                        v[1] += 10.48-.64*abs(v[0])+max(0,abs(v[2])-29)**2*.07
                    yield role,m
        yield 'ridge',block(-.26,.26,10.8,11.23,z,z+.5).apply_translation([0,max(0,abs(z)-29)**2*.07,0])


def members():
    yield 'pond',block(-40,40,-1,-.5,-35,35)
    for x,z in SITES:
        for role,m in island():
            yield role,m.apply_translation([x,0,z])
    for x in (-35,35):
        for role,m in gallery():
            yield role,m.apply_translation([x,0,0])
    for z in (-11,11):
        for j in range(-80,80):
            x = j*.4
            h = 1+2*(1-(x/32)**2)
            yield 'board',block(x,x+.4,h,h+.14,z-2,z+2)
            for s in (-1,1):
                a = z+s*1.85
                yield 'red',block(x,x+.4,h+1.2,h+1.35,a-.12,a+.12)
                yield 'renji',block(x,x+.08,h+.14,h+1.2,a-.06,a+.06)
                yield 'sill',block(x,x+.4,h-.54,h,a-.2,a+.2)
                if not j%10:
                    yield 'hashira',block(x,x+.4,-.5,h-.54,a-.2,a+.2)
