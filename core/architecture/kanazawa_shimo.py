"""Shimo: speculative castle watchwalk and snow rigging, metres Y up.
Two straight spans per straw stay approximate sag; no elasticity or load model.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import renritsu
from .garan import place
from .hikone_kaidan import journal
from .kanazawa_tsuri import pine, pole
from .nagoya_enso import rod
from .kigumi import block, sori

GROVE = [(20+15*i,-31-16*j) for j in range(2) for i in range(-4,5)]
SPAN = np.hypot(5.3,13)/2


def bush(a,b,r,R):
    m = journal(a,b,r,R)
    m.vertices[:] = m.vertices[:,[1,2,0]]
    return m


def head(r=.115):
    for s in (-1,1):
        z = s*.81
        yield 'bearing',bush(z-.12,z+.12,r+.004,.38)
        yield 'cheek',block(-.38,.38,-.62,-.38,z-.12,z+.12)
    yield 'sill',block(-.23,.23,-.9,-.62,-.98,.98)


def winch(r=.115):
    yield 'shaft',rod(0,-1.18,1.18,r)
    for s in (-1,1):
        z = s*.45
        yield 'drum',bush(z-.14,z+.14,r,.25)
        for d in (-1,1):
            c = z+d*.18
            yield 'rim',bush(c-.04,c+.04,r,.3)
        yield 'stop',bush(s*1.04-.08,s*1.04+.08,r,.22)
    for k in range(6):
        m = block(.22,.98,-.055,.055,-1.12,-.96)
        yield 'lever',m.apply_transform(rotation_matrix(k*np.pi/3,[0,0,1]))


def crown():
    for s in (-1,1):
        x = s*.46
        yield 'jaw',block(x-.24,x+.24,-.12,.12,-.7,.7)
        yield 'lock',block(-.22,.22,-.12,.12,x-.24,x+.24)


def groups(t):
    for j,(x,z) in enumerate(GROVE):
        zero = t*0
        angle = 1.15*(1-np.cos(np.pi*t/5+j*.73))
        h = 18-.28*angle
        def pos(y):
            return np.column_stack((x+zero,y+zero,z+zero))
        yield pos(20.9),0,angle,winch()
        yield pos(h),0,None,crown()
        falls = [('fall',pole((.28,0,s),(.28,-1,s),.03)) for s in (-.45,.45)]
        yield pos(20.9),0,None,falls,np.column_stack((1+zero,20.9-h,1+zero))
        # Solve the inward elbow of two equal lengths in the radial plane.
        slope = np.arctan2(h-5,-5.3)
        bend = np.arccos(np.minimum(1,np.hypot(h-5,5.3)/(2*SPAN)))
        for i in range(36):
            yaw = i*np.pi/18-np.pi/2
            direction = np.array([np.cos(yaw),0,-np.sin(yaw)])
            root = pos(5)+6*direction
            for a in (slope+bend,slope-bend):
                yield root,yaw,a,[('straw',pole((0,0,0),(SPAN,0,0),.038))]
                root = root+SPAN*(np.cos(a)[:,None]*direction+np.sin(a)[:,None]*[0,1,0])


def watchwalk():
    for y in (.4,5.4):
        for x in range(-48,49,4):
            for z in (-3,3):
                yield 'post',block(x-.2,x+.2,y,y+4.3,z-.2,z+.2)
                yield 'gold',block(x-.32,x+.32,y+4.3,y+4.6,z-.36,z+.36)
            if y<1:
                yield 'foot',block(x-.18,x+.18,0,.28,-3.5,3.5)
            ends = [(-4,-1),(1,4)] if y<1 and x==0 else [(-4,4)]
            for a,b in ends:
                yield 'nuki',block(x-.18,x+.18,y+4.6,y+4.88,a,b)
            if y>1:
                yield 'king',block(x-.15,x+.15,10.28,13.3,-.15,.15)
        for z in (-3,3):
            yield 'beam',block(-49,49,y+4,y+4.3,z-.23,z+.23)
            yield 'red',block(-49,49,y+1,y+1.13,z-.09,z+.09)
            for i in range(-195,196):
                if i%16 not in (0,1,15):
                    yield 'rail',block(i/4-.04,i/4+.04,y,y+1,z-.04,z+.04)
        for i in range(-14,14):
            cuts = [(-49,-4),(4,49)] if y>1 and -4<=i<4 else [(-49,49)]
            for a,b in cuts:
                yield 'board',block(a,b,y-.12,y,i/4,(i+1)/4)
    for s in (-1,1):
        z = s*.92
        m = block(-4,4,0,.25,z-.08,z+.08)
        m.vertices[:,1] += .4+.625*(m.vertices[:,0]+4)
        yield 'string',m
    for i in range(25):
        x = -4+i*.32
        yield 'tread',block(x,x+.32,.52+.2*i,.6+.2*i,-.84,.84)
    yield from sori(50,5,4.9,3,10.3)
    yield 'ridge',block(-45.1,45.1,13.3,13.65,-.22,.22)


def fixed():
    yield from renritsu.members()
    yield 'ice',block(-49,89,-.5,0,-56,-11)
    yield from place(watchwalk(),20,-18)
    for x,z in GROVE:
        for role,m in place(pine(),x,z):
            if role!='gold':
                yield role,m
        for role,m in head():
            yield role,m.apply_translation([x,20.9,z])


def members():
    yield from fixed()
    for p,yaw,a,parts,*scale in groups(np.zeros(1)):
        frame = rotation_matrix(yaw,[0,1,0])
        if a is not None:
            frame = frame@rotation_matrix(a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in parts:
            if scale:
                m.apply_scale(scale[0][0])
            yield role,m.apply_transform(frame)
