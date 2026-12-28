"""Riga ship exchange study: twin upturned hulls. Invented scarf, metres Y up."""
import numpy as np
import trimesh
from .kigumi import block, solid, _U, _V, _W


def scarf():
    """One continuous hooked timber per side. Cross-drives bear between hook heels."""
    profile = [(-6,0),(1.5,0),(1.5,.65),(.5,.65),(.5,.35),
               (-1.5,.35),(-1.5,1),(-6,1)]
    cap = [(0,1,5),(1,4,5),(1,3,4),(1,2,3),(0,5,6),(0,6,7)]
    faces = [(c,b,a) for a,b,c in cap]+[(a+8,b+8,c+8) for a,b,c in cap]
    for a in range(8):
        b = (a+1)%8
        faces.extend([(a,b,b+8),(a,b+8,a+8)])
    stock = trimesh.Trimesh([(x,y,z) for z in (-.5,.5) for x,y in profile],faces,process=False)
    yield 'heel',stock
    upper = stock.copy()
    upper.vertices = [0,1,0]-upper.vertices*[1,1,-1]
    yield 'hook',upper
    z = 1.6*_W-.8
    for i in (0,1):
        x = np.where(_U==i,i-.5,.32*z)
        yield 'drive',solid(np.column_stack((x,.35+.3*_V,z)))


def breadth(x):
    stations = np.arange(-42,43,3)
    return np.interp(x,stations,12-7*(stations/42)**4)


def plank(x,t,side,base,depth):
    # A common fractional girth grid keeps seams closed even at the narrow stems.
    z = side*(.5+(breadth(x)-.5)*t)
    y = base-5*t-7*t*t+depth*_V
    return solid(np.column_stack((x,y,z)))


def hull():
    for x in range(-36,37,12):
        for role,m in scarf():
            yield role,m.apply_translation([x,21,0])
    for s in (-1,1):
        v = _W if s>0 else 1-_W
        for i in range(-84,84):
            x = (i+_U)/2
            for j in range(36):
                yield 'kawara',plank(x,(j+v)/36,s,21.8,.2)
            yield 'strake',solid(np.column_stack((x,9+.8*_V,s*breadth(x)+.24*(_W-.5))))
        for i in range(-42,42,3):
            x = i+.4*_U
            for j in range(36):
                yield 'rib',plank(x,(j+v)/36,s,21.3,.5)
            z = s*breadth(i+.2)
            yield 'mast',block(i,i+.4,0,8.4,z-.32,z+.32)
            for j in range(1,10):
                a = i+.3*j+.2
                b = s*breadth(a)
                yield 'lath',block(a-.05,a+.05,0,8.4,b-.08,b+.08)
            for h in (2,5,8):
                u = i+3*_U
                yield 'belt',solid(np.column_stack((u,h+.22*_V,s*breadth(u)+.32*(_W-.5))))
    for i in range(-42,42,3):
        r = breadth(i+.2)+.46
        yield 'tie',block(i,i+.4,8.4,9,-r,r)
        yield 'king',block(i,i+.4,9,21,-.23,.23)
        for s in (-1,1):
            v = _W if s>0 else 1-_W
            y = 9+7*_V*(1+.32*v/(r*.72))
            z = s*(.23+(r*.72+.32*v)*(1-_V))
            yield 'brace',solid(np.column_stack((i+.4*_U,y,z)))
            if abs(i)<32:
                yield 'counter',block(i+.45,i+2.95,0,1.2,5*s-1,5*s+1)
                for j in range(6):
                    a = i+.5+.4*j
                    yield 'amber',block(a,a+.33,1.2,1.48,5*s-.8,5*s+.8)
    for s in (-1,1):
        x = 42*s
        for z in (-4,4):
            yield "jamb",block(x-.18,x+.18,0,9,z-.2,z+.2)
        yield "lintel",block(x+.21*s-.1,x+.21*s+.1,8.5,9,-5,5)
        for j in range(-19,20):
            t = max(0,(abs(j)*.25-.5)/4.5)
            yield 'fan',block(x-.11,x+.11,9,21.8-5*t-7*t*t,.25*j-.08,.25*j+.08)
        yield 'stem',block(x+.21*s-.1,x+.21*s+.1,9,24,-.3,.3)
        yield 'amber',block(x+.21*s-.22,x+.21*s+.22,24,24.7,-.4,.4)
        for h in (12,16,20):
            r = {12:4,16:3,20:1.5}[h]
            yield 'belt',block(x-.14,x+.14,h,h+.24,-r,r)


def members():
    yield 'water',block(-52,52,-2,-1.8,-38,38)
    for i in range(-94,94):
        yield 'board',block(i/2,(i+1)/2,-.32,0,-32,32)
    for x in range(-45,46,3):
        yield 'sleep',block(x-.24,x+.24,-.8,-.32,-32,32)
        for z in range(-30,31,5):
            yield 'pile',block(x-.22,x+.22,-1.8,-.8,z-.22,z+.22)
    for z in (-16,16):
        for role,m in hull():
            yield role,m.apply_translation([0,0,z])
