"""Five festival theatres for Nagahama. Conjectural mawari-butai, Y up, metres."""
from math import pi, cos
import numpy as np
import trimesh
from .chichibu import roundwood
from .garan import place
from .kigumi import block
from .nagahama import roof, SIGNS
from .woolhall import cut_stock


def kingbox():
    """Square heel locked across both cheeks; round journal above the shoulder."""
    z = [-.84,-.36,-.12,.12,.36,.84]
    for role,m in [
        ('box',cut_stock([-.84,-.36,.36,.84],[0,.16,.66,.9,1.12],z,
                         lambda i,j,k: not j or not (i==1 and 1<=k<=3 or j==2 and k==2))),
        ('heel',cut_stock([-.36,.36],[.16,.66,.9,1.12],z[1:-1],lambda i,j,k: j!=1 or k!=1)),
        ('wedge',block(-1.18,1.18,.66,.9,-.12,.12))]:
        v = m.vertices
        mask = np.isclose(v[:,1],.9)
        v[mask,1] += .09*v[mask,0]
        yield role,m
    yield 'journal',roundwood(.32,.43,0,1.12,0)
    yield 'hub',roundwood(.7,.44,0,1.16,0,.33)


def turn(m,t):
    return m.apply_transform(trimesh.transformations.rotation_matrix(t,[0,1,0]))


def race(radius,t):
    """Free rollers orbit at half deck speed (ideal centreline rolling)."""
    for i in range(72):
        a = i*pi/36
        for role,y,angle in [('bed',0,a),('shoe',1.32,a+t)]:
            m = block(radius-.46,radius+.46,y,.72 if not y else 1.6,-1,1)
            v = m.vertices
            v[:,2] *= v[:,0]*np.tan(pi/72)
            yield role,turn(m,angle)
        if i%3==0:
            roller = trimesh.creation.cylinder(.3,.78,sections=32)
            turn(roller,pi/2)
            roller.apply_transform(trimesh.transformations.rotation_matrix(-radius*t/.6,[1,0,0]))
            yield 'roller',turn(roller.apply_translation([radius,1.02,0]),a+t/2)


def stage(t):
    yield from kingbox()
    for r in (3,6):
        yield from race(r,t)
    yield 'deck',turn(roundwood(7,.35,0,1.6,0),t)
    for j in range(45):
        x = (j-22)*.24
        h = 6.6+.65*cos(x*1.3)
        yield ('jade','ink','red')[j//3%3],turn(block(x-.12,x+.12,1.95,h,2.4,2.5),t)
        yield 'gold',turn(block(x-.12,x+.12,h,h+.18,2.36,2.54),t)
    for j,robe in enumerate(('red','jade','plum','red','jade')):
        x = 1.85*(j-2)
        yield robe,turn(block(x-.38,x+.38,1.95,3.18,-1.4,-.8),t)
        yield 'gold',turn(block(x-.4,x+.4,2.54,2.72,-1.42,-.78),t)
        yield 'paper',turn(roundwood(.29,.48,x,3.18,-1.1),t)
        yield 'ink',turn(roundwood(.31,.23,x,3.66,-1.1),t)
        for s in SIGNS:
            yield robe,turn(block(x+s*.58-.2,x+s*.58+.2,2.45,3.14,-1.45,-.75),t)


def gallery(w,y):
    for i in range(60):
        x = (i-29.5)*w/30
        yield 'board',block(x-w/60,x+w/60,y,y+.24,-w,-w+3)
        yield 'red',block(x-.056,x+.056,y+.24,y+1.28,-w,-w+.14)
        yield 'renji',block(x-.06,x+.06,y+1.28,y+3.65,-w+2.7,-w+2.82)
        if i%3==1:
            yield 'lamp',roundwood(.32,.91,x,y-.91,-w+.36)
    yield 'gold',block(-w,w,y+1.28,y+1.42,-w-.08,-w+.22)
    yield 'nuki',block(-w,w,y+3.65,y+4,-w+2.6,-w+3)


def hall(levels,t):
    yield from stage(t)
    top = 10+4*levels
    for q in range(4):
        for i in range(-4,4):
            x = i*3
            for z,h in [(-12,top),(-15,top)]:
                yield from place([('ishi',block(x-.53,x+.53,0,.54,z-.53,z+.53)),
                                  ('pillar',block(x-.32,x+.32,.54,h,z-.32,z+.32))],0,0,q)
                for j in range(4):
                    b = .46+.29*j
                    yield from place([('gold' if j%2 else 'red',block(x-b,x+b,h-1.2+.3*j,h-.9+.3*j,z-b,z+b))],0,0,q)
        for i in range(levels+1):
            yield from place([("beam",block(-15,15,5.6+i*4,6+i*4,-15,-14.6))],0,0,q)
            yield from place(gallery(15,6+i*4),0,0,q)
        for row in range(5):
            for i in range(-11,12):
                x,z = i*.94,-8-row*.76
                if abs(i)>1:
                    yield from place([('seat',block(x-.44,x+.44,0,1.3+row*.4,z-.35,z+.35)),
                                      ('mat',block(x-.41,x+.41,1.3+row*.4,1.4+row*.4,z-.33,z+.33))],0,0,q)
    for i in range(-12,13,3):
        yield 'nuki',block(-13,13,top,top+.6,i-.24,i+.24)
        for x in range(-12,13,3):
            h = top+.52+8*(1-abs(x)/16)**1.55
            yield 'strut',block(x-.15,x+.15,top+.6,h-.24,i-.14,i+.14)
        h = top+.52+8*(1-abs(i)/16)**1.55
        yield 'purlin',block(i-.15,i+.15,h-.24,h,-16,16)
    for s in SIGNS:
        for i in range(-27,27):
            m = block(i*.5,i*.5+.5,top+.6,top+1,12*s-.1,12*s+.1)
            x,y,z = m.vertices.T
            high = y>top+.8
            y[high] = top+.52+8*(1-abs(x[high])/16)**1.55
            yield 'plaster',m
    yield from roof(16,17,top+.8,8,32,80)
    for q in range(4):
        for j in range(8):
            for i in range(72):
                m = block(14+j*.5,14.5+j*.5,0,.14,i/36-1,(i+1)/36-1)
                x,y,z = m.vertices.T
                y += 11.6-.38*(x-14)+.86*z**8
                z *= x
                yield from place([('kawara',m)],0,0,q)


def members():
    for i in range(-2,3):
        yield from place(hall(5-abs(i),i*.32),39*i,-8*abs(i))
