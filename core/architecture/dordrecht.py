"""Imagined Dordrecht shipwrights' bourse. Five parallel Dutch balances, Y up."""
import numpy as np
import trimesh
from .kigumi import block, wedged_bent
from .woolhall import cut_stock

SIGNS = (-1,1)


def cradle():
    """Split journal. Turn the square throat into two matching semicircles."""
    a = np.linspace(-.36,.36,13)
    xs = [-1.1,-.92,-.83,-.71,-.62,*a,.62,.71,.83,.92,1.1]
    zs = [-.36,-.16,.16,.36]
    def shape(m):
        x,y,z = m.vertices.T
        edge = np.isclose(np.maximum(abs(x),abs(y)),.36)
        x[edge],y[edge] = np.array([x[edge],y[edge]])*.36/np.hypot(x[edge],y[edge])
        y[np.isclose(y,1.0)] += .16*z[np.isclose(y,1.0)]
        return m
    def tongue(i,k):
        return k==1 and (1<=i<=3 or 18<=i<=20)
    yield 'bed',shape(cut_stock(xs,[-.8,*a[:7],.82,1.,1.2],zs,
        lambda i,j,k: j==0 or j<=6 and not 5<=i<17 or j>=7 and tongue(i,k) and not (j==8 and i in (2,19))))
    yield 'cap',shape(cut_stock(xs,[*a[6:],.82],zs,
        lambda i,j,k: (j==6 or not 5<=i<17) and not tongue(i,k)))
    for s in SIGNS:
        yield 'tusk',shape(block(s*.77-.06,s*.77+.06,.82,1.,-.61,.61))


def bridge(degrees):
    if not 0<=degrees<=70:
        raise ValueError('balance travel')
    t = np.radians(degrees)
    rot = trimesh.transformations.rotation_matrix(t,[0,0,1])
    for s in SIGNS:
        for h,z in [(4,4),(15,5.4)]:
            for role,m in cradle():
                yield role,m.apply_translation([-11,h,s*z])
            yield 'pier',block(-11.5,-10.5,-1,h-.8,s*z-.42,s*z+.42)
            pin = trimesh.creation.cylinder(.354,height=1.3,sections=48)
            yield 'journal',pin.apply_transform(rot).apply_translation([-11,h,s*(z-.21)])
        def swing(h,a,b,c,d,u,v):
            return block(a,b,c,d,*sorted((s*u,s*v))).apply_transform(rot).apply_translation([-11,h,0])
        yield 'arm',swing(15,-7,15,-.42,.42,3.94,4.54)
        yield 'girder',swing(4,-.5,22,-.4,.4,2.54,3.14)
        yield 'rail',swing(4,.6,21.8,1.6,1.75,2.66,2.8)
        for i in range(1,22):
            yield 'stile',swing(4,i-.06,i+.06,.56,1.6,2.67,2.79)
        x,y = -11+14*np.cos(t),4+14*np.sin(t)
        yield 'rod',block(x-.08,x+.08,y,y+11,s*3.75-.08,s*3.75+.08)
        for h,u,v in [(4,3.14,3.92),(15,3.6,3.94)]:
            yield 'bolt',swing(h,13.89,14.11,-.11,.11,u,v)
    for i in range(88):
        yield 'deck',swing(4,i/4,(i+1)/4,.4,.56,-3.14,3.14)
    for i in range(10):
        yield 'ballast',swing(15,-7,-5,-1+i*.2,-.8+i*.2,-3.94,3.94)


def exchange(h):
    """Local gabled hall with a clear central trading lane and flanking stalls."""
    for z in range(-12,13,3):
        yield from wedged_bent(8,z,4.56,h)
        yield 'king',block(-.17,.17,h-.29,h+10,z-.15,z+.15)
        for s in SIGNS:
            for i in range(10):
                m = block(i,i+1,h,h+.32,z-.14,z+.14)
                m.vertices[:,1] += 10-1.25*m.vertices[:,0]
                yield 'rib',m.apply_scale([s,1,1])
            if z<12:
                for i in range(6):
                    for j in range(9):
                        yield 'glass',block(s*8-.05,s*8+.05,5+j,5.96+j,z+.5*i,z+.5*i+.46)
                for x in (4,6):
                    for u in (.3,2.7):
                        yield 'leg',block(s*x-.1,s*x+.1,4.56,5.52,z+u-.1,z+u+.1)
                yield 'desk',block(s*5-1.2,s*5+1.2,5.52,5.7,z,z+3)
    for s in SIGNS:
        yield 'lintel',block(s*8-.21,s*8+.21,14,h-.8,-12,12)
        for x in (2,4,6):
            y = h+10-1.25*x
            m = block(x-.13,x+.13,y-.24,y,-12,12)
            m.vertices[:,1] -= 1.25*(m.vertices[:,0]-x)
            yield 'purlin',m.apply_scale([s,1,1])
        for i in range(24):
            for j in range(-36,36):
                m = block(*sorted((s*i*.4,s*(i+1)*.4)),h+.32,h+.49,j*.375,(j+1)*.375)
                m.vertices[:,1] += 10-1.25*abs(m.vertices[:,0])
                yield 'pantile',m
        for i in range(-8,8):
            top = h+10-1.25*max(i,-1-i)
            for j in range(6):
                if abs(i+.5)>3 or j>=3:
                    yield 'panel',block(i,i+1,4.56+j*1.6,6.16+j*1.6,s*12-.11,s*12+.11)
            yield 'gable',block(i,i+1,14.16,top+1,s*12-.13,s*12+.13)
            yield 'trim',block(i,i+1,top+1,top+1.23,s*12-.22,s*12+.22)
            for j in range(8):
                if abs(i+.5)>3 and j in (1,2,4,5) or abs(i+.5)<3 and j in (4,5,6,7):
                    yield 'glass',block(i+.08,i+.92,5+j*1.5,6.39+j*1.5,s*12.14-.03,s*12.14+.03)
        yield 'ridge',block(-.22,.22,h+10.4,h+10.85,*sorted((0,s*13.5)))


def members():
    yield 'water',block(-50,50,-1.2,-1,-54,54)
    for i,t in enumerate((0,34,70,48,14)):
        z = 20*i-40
        for r,m in bridge(t):
            yield r,m.apply_translation([0,0,z])
        for s in SIGNS:
            if s<0:
                yield 'apron',block(-12,-11.56,4.31,4.56,z-3.14,z+3.14)
            for j in range(80):
                yield 'board',block(*((11,49) if s>0 else (-49,-12)),4.31,4.56,z-10+j/4,z-9.75+j/4)
            for j in range(-10,10,4):
                yield 'sill',block(s*30-18,s*30+18,3.8,4.31,z+j-.25,z+j+.25)
                for x in range(13,49,5):
                    yield 'pile',block(s*x-.3,s*x+.3,-1,3.8,z+j-.3,z+j+.3)
            for r,m in exchange(15+2*(2-abs(i-2))):
                yield r,m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0])).apply_translation([s*34,0,z])
