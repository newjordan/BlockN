"""Hōran-enya inspired five-boat dance fleet. Invented rocking stages; Y up, metres."""
import numpy as np
import trimesh
from .akita import rod
from .chichibu import roundwood
from .garan import place
from .kigumi import wedged_bent
from .nagahama import roof, SIGNS
from .woolhall import block, cut_stock


FLEET = [(22*i,10*abs(i)) for i in range(-2,3)]


def journal(r,h,bore=0):
    m = roundwood(r,h,0,-h/2,0,bore)
    return m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))


def saddle():
    """Square bush slides between horns; twin Z drifts retain the removable lintel."""
    xs = [-1.22,-1.1,-1,-.9,-.8,-.62,.62,.8,.9,1,1.1,1.22]
    ys = [-2,-.62,.62,.8,.91,1.08]
    zs = [-.3,-.14,.14,.3]
    yield 'fork',cut_stock(xs,ys,zs,lambda i,j,k: j==0 or (i!=5 if j==1 else
                          i in (1,2,3,7,8,9) and k==1 and not (j==3 and i in (2,8))))
    yield 'cap',cut_stock(xs,ys[2:],zs,lambda i,j,k: not (i in (1,2,3,7,8,9) and (k==1 or j==1 and i in (2,8))))
    for x in (-.95,.95):
        yield 'drift',block(x-.05,x+.05,.8,.91,-.46,.46)
    bush = journal(.62,.6,.364)
    xy = bush.vertices[:,:2]
    mask = np.linalg.norm(xy,axis=1)>.5
    xy[mask] *= .62/np.abs(xy[mask]).max(1)[:,None]
    yield 'bush',bush


def rocker():
    yield 'shaft',journal(.36,4.1)
    for s in SIGNS:
        yield 'stop',journal(.52,.2,.36).apply_translation([0,0,s*1.91])
    yield 'bearer',block(-8,8,.36,.7,-1,1)
    for i in range(-32,32):
        x = i*.25
        yield 'mat' if i%4 else 'gold',block(x,x+.25,.7,.84,-1.14,1.14)
        for s in SIGNS:
            yield 'scarlet',block(x+.09,x+.16,.84,1.64,s-.04,s+.04)
    for s in SIGNS:
        yield 'rail',block(-8,8,1.64,1.74,s-.08,s+.08)
        x = s*7.7
        yield 'pole',block(x-.09,x+.09,.84,6,-.09,.09)
        yield 'silk',block(min(x,x-2*s),max(x,x-2*s),3,6,-.04,.04)
        yield 'gold',rod((6.7*s,4.5,-.08),(6.7*s,4.5,.08),.78)


def hull():
    def bend(m):
        x,y,z = m.vertices.T
        u = np.maximum(0,(abs(z)-14)/6)
        x *= 1-.95*u**1.6
        y += 3*u**2
        return m
    for i in range(-40,40):
        z = i*.5
        yield 'keel' if i==-40 else 'sole',bend(block(-4,4,-1,-.74,z,z+.5))
        yield 'deck',bend(block(-4,4,1.76,2,z,z+.5))
        for s in SIGNS:
            for j in range(10):
                h = -.74+.25*j
                yield 'strake' if j%3 else 'lacquer',bend(block(4*s-.12,4*s+.12,h,h+.25,z,z+.5))
            yield 'gold',bend(block(4*s-.12,4*s+.12,2,2.14,z,z+.5))
    for z in range(-14,15):
        yield 'rib',block(-3.88,3.88,-.74,1.76,z-.1,z+.1)
    for s in SIGNS:
        yield 'stem',block(-.21,.21,2,6,20*s-.12,20*s+.12)
        for i in range(-9,10):
            z = i*.8
            yield 'oar',rod((s*3,2.65,z),(s*7,.15,z+1),.08)
            yield 'blade',rod((s*7,.15,z+1),(s*8,-.475,z+1.25),.19)


def shrine():
    for level in range(2):
        w = 3-level
        base = 2+level*6
        for z in range(-6,7):
            yield from wedged_bent(w,z,base,base+4.5)
            yield 'beam',block(-w-1,w+1,base+4.5,base+4.8,z-.16,z+.16)
            for s in SIGNS:
                yield 'paper',roundwood(.32,1.2,(w+.6)*s,base+3.3,z)
        for x in range(-w,w+1):
            h = base+5.4+3*(1-abs(x)/(w+2))**1.55
            yield 'purlin',block(x-.12,x+.12,base+4.8,h if level else 7.8,-6.4,6.4)
        if not level:
            for i in range(-16,16):
                yield 'floor',block(i*.2,i*.2+.2,7.8,8,-6.4,6.4)
        for role,m in roof(w+2,8,base+5.68,3,20,42):
            x,_,z = m.bounds.mean(0)
            if level or role!="ridge" and (abs(x)>3.2 or abs(z)>6.5):
                yield role,m
    yield 'mast',block(-.14,.14,17.35,24,-.14,.14)
    for i in range(13):
        y = 18+i*.45
        yield 'silk' if i%2 else 'gold',block(.14,3.8,y,y+.45,-.06,.06)


def boat():
    yield from hull()
    yield from shrine()
    for end in SIGNS:
        for s in SIGNS:
            for role,m in saddle():
                yield role,m.apply_translation([0,4,end*11+s*1.5])
        for role,m in rocker():
            yield role,m.apply_translation([0,4,end*11])


def members():
    yield 'water',block(-57,57,-2,0,-49,69)
    for x,z in FLEET:
        yield from place(boat(),x,z)
