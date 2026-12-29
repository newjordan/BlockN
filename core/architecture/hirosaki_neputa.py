"""Hirosaki Neputa — imagined festival carriage courts. Metres, Y up."""
import numpy as np
import trimesh
from .kigumi import block
from .woolhall import cut_stock
from .tokushima_awa import canopy


TEETH = np.arange(18)*.1-.85


def journal(tooth):
    # Octagonal eye; cheeks step down into individual blind sockets.
    xs = [-.18,-.1,-.075,0,.075,.1,.18]
    ys = [-.64,-.43,-.075,0,.075,.18] if tooth else [-.18,-.075,0,.075,9]
    d = .018 if tooth else .03
    m = cut_stock(xs,ys,[-d,d],lambda i,j,k: not (
        i in (2,3) and j in (1+tooth,2+tooth) or tooth and j==0 and i in (0,5)))
    v = m.vertices
    corners = np.all(np.isclose(abs(v[:,:2]),.075),axis=1)
    v[corners,:2] /= np.sqrt(2)
    return m


def comb(opening=1):
    if not 0<=opening<=1:
        raise ValueError('outside fan travel')
    zs = [-.92,*(z+s for z in TEETH for s in (-.018,.018)),.92]
    yield 'bed',cut_stock([-.27,-.1,.1,.27],[-.78,-.64,-.43],zs,
                          lambda i,j,k: not (i==1 and j and k%2))
    yield 'pin',trimesh.creation.cylinder(.068,1.94,sections=16)
    tooth,rib = journal(True),journal(False)
    for i,z in enumerate(TEETH):
        yield 'tooth',tooth.copy().apply_translation([0,0,z])
        if i==17:
            break
        pose = trimesh.transformations.rotation_matrix((8-i)*opening*.14,[0,0,1])
        pose[2,3] = z+.05
        yield 'rib',rib.copy().apply_transform(pose)
        for j in range(12):
            a = 3+j*.5
            panel = block(-1,1,a,a+.5,.03,.032)
            panel.vertices[:,0] *= panel.vertices[:,1]*np.tan(.07)
            ink = 'red' if j in (0,11) else ('gold','paper','sea','red')[(j+abs(i-8)//2)%4]
            yield ink,panel.apply_transform(pose)


def carriage(opening):
    yield from comb(opening)
    for x in (-2,2):
        yield 'axle',trimesh.creation.cylinder(.15,3.6,sections=12).apply_translation([x,-1.88,0])
        for s in (-1,1):
            yield 'wheel',trimesh.creation.annulus(.15,.95,.24,sections=24).apply_translation([x,-1.88,1.55*s])
    for z in (-1,1):
        yield 'runner',block(-4,4,-1.73,-1.38,z-.18,z+.18)
    for i in range(-14,14):
        yield 'board',block(i*.25,(i+1)*.25,-1.38,-1.2,-1.3,1.3)
    yield 'dais',block(-1,1,-1.2,-.78,-1.1,1.1)


def hall(h):
    yield from canopy(h)
    for s in (-1,1):
        x = 10*s
        for z in (-5,0,5):
            yield 'ishi',block(x-.68,x+.68,0,.5,z-.68,z+.68)
            yield 'hashira',block(x-.4,x+.4,.5,h,z-.4,z+.4)
        yield 'plate',block(x-.32,x+.32,h,h+.48,-10,10)
        for z in range(-10,10,5):
            yield 'paper',block(x-.025,x+.025,.3,h-1,z+.42,z+4.58)
            for j in range(13):
                a = z+.5+j/3
                yield 'renji',block(x+.025,x+.1,.3,h-1,a,a+.06)
            for j in range(h):
                yield 'rail',block(x-.1,x-.025,j+.26,j+.34,z+.4,z+4.6)
    for i in range(5):
        for role,m in carriage([.38,.6,.84,.52,1][i]):
            yield role,m.apply_translation([0,2.83,-7+6*i])
    for j in range(108):
        a = -11+j*.32
        yield 'road',block(-9,9,-.16,0,a,a+.318)


def members():
    for i in range(-3,4):
        for role,m in hall(29-4*abs(i)):
            yield role,m.apply_translation([29*i,0,4*i*i])
