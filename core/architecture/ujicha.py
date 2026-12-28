"""Uji-inspired tea hillside: four ventilated drying lofts and rolling floors. Y up."""
import numpy as np
import trimesh
from .garan import slope
from .kigumi import block
from .stave import _pierced


def ring(inner,outer,y,h):
    m = trimesh.creation.annulus(inner,outer,height=h,sections=32)
    return m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0])).apply_translation([0,y+h/2,0])


def pivot():
    """Fixed poppet, free rubbing disc, square-ended journal and through cotter."""
    yield 'poppet',block(-.32,.32,0,.72,-.32,.32)
    yield 'journal',trimesh.creation.cylinder(.12,segment=[[0,.72,0],[0,.92,0]],sections=32)
    yield 'disc',ring(.124,1.08,.72,.19)
    yield 'band',ring(1,1.08,.91,.09)
    yield 'head',_pierced([(-.08,.92),(.08,.92),(.08,1.24),(-.08,1.24)],
                          [(-.04,1),(.04,1),(.04,1.08),(-.04,1.08)],-.08,.16)
    yield 'cotter',block(-.04,.04,1,1.08,-.32,.32)
    yield 'washer',ring(.121,.25,.92,.08)


def loft():
    for i in range(20):
        yield 'board',block(-18,18,3.42,3.6,i*.25,(i+1)*.25)
    for x in range(-18,19,3):
        for z in (-5,0,5):
            yield 'ishi',block(x-.32,x+.32,0,.32,z-.32,z+.32)
            yield 'post',block(x-.16,x+.16,.32,6.6,z-.16,z+.16)
        yield 'joist',block(x-.14,x+.14,3.14,3.42,-.3,5.3)
        yield 'tie',block(x-.15,x+.15,6.6,6.9,-5.5,5.5)
        for z in (-1,1):
            yield 'strut',block(x-.11,x+.11,6.9,9.45,z-.12,z+.12)
    for x in range(-18,18,3):
        for z in (-2.5,2.5):
            for role,m in pivot():
                yield role,m.apply_translation([x+1.5,0,z])
        for z in (1,4):
            for a in (.35,2.65):
                yield 'rack',block(x+a-.06,x+a+.06,3.6,5.96,z-.52,z+.52)
            for j in range(6):
                y = 3.88+.4*j
                yield 'tray',block(x+.41,x+2.59,y,y+.055,z-.5,z+.5)
                yield 'leaf',block(x+.46,x+2.54,y+.055,y+.103,z-.45,z+.45)
        for z in (-5,5):
            yield 'plaster',block(x+.16,x+2.84,2.64,3.6,z-.1,z+.1)
            for j in range(11):
                yield 'louvre',block(x+.16,x+2.84,3.6+.25*j,3.71+.25*j,z-.16,z+.16)
            if x not in (-3,0):
                for j in range(14):
                    a = x+.19+j*.19
                    yield 'renji',block(a,a+.075,0,2.64,z-.06,z+.06)
    for s in (-1,1):
        # Raised ridge monitor exhausts the drying aisles.
        for j in range(4):
            yield 'vent',block(-18,18,8.42+j*.2,8.53+j*.2,s-.1,s+.1)
        for z,y in [(5*s,6.9),(s,8.1)]:
            yield 'plate',block(-18.6,18.6,y,y+.22,z-.14,z+.14)
        for start,end,rows,h in [(1,6.5,22,8.62),(0,1.75,7,9.75)]:
            def pitch(x,z):
                return h-.30*abs(z)+.13*np.maximum(abs(x)-16,0)**2
            a,b = sorted([start*s,end*s])
            for i in range(-37,38):
                yield slope('rafter',i*.5-.07,i*.5+.07,a,b,pitch,.17)
            for j in range(rows):
                for i in range(-38,38):
                    x,z = i*.5,a+j*.25
                    tile = slope('kawara',x,x+.5,z,z+.25,pitch,.09)
                    tile[1].vertices[:,1] += .17
                    yield tile
    yield slope('ridge',-19,19,-.14,.14,lambda x,z:10.01+.13*np.maximum(abs(x)-16,0)**2,.26)
    for x in (-18,18):
        yield 'gable',block(x-.12,x+.12,6.9,8.32,-1,1)
        for s in (-1,1):
            a,b = sorted((s,5*s))
            m = block(x-.12,x+.12,6.9,7,a,b)
            top = m.vertices[:,1]>6.95
            m.vertices[top,1] = 8.62-.3*abs(m.vertices[top,2])
            yield 'gable',m
        a,b = sorted((x,x+2*np.sign(x)))
        yield 'landing',block(a,b,3.42,3.6,3.54,5)
        for j in range(18):
            z = -1.5+.28*j
            yield 'tread',block(a,b,.2*j,.2*j+.2,z,z+.28)


def members():
    for k in range(4):
        y,z = 3.6*k,16*k
        yield 'earth',block(-21,21,-.6,y,z-8,z+8)
        for role,m in loft():
            yield role,m.apply_translation([0,y,z])
        if k:
            for j in range(18):
                for s in (-1,1):
                    a,b = sorted((21*s,23*s))
                    yield 'approach',block(a,b,-.6,y-3.4+.2*j,z-14+.34*j,z-13.66+.34*j)
                for i in range(-10,10):
                    x = i*2+(j%2)*.9
                    yield 'ishi',block(x,x+1.99,y-3.6+j*.2,y-3.405+j*.2,z-8.18,z-8)
