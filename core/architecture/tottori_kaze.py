"""Tottori Kaze — speculative hinoki wind survey ridge, metres Y up.
Five instruments share a walk; each propeller turns in its own yawing frame.
"""
from math import pi, sin, cos
import numpy as np
import trimesh
from .bonsho import rod
from .garan import place
from .kigumi import sori, tokyo
from .mino import sleeve
from .woolhall import block, cut_stock


AXES = [(22*i,6*n+6,0) for i,n in zip(range(-2,3),(2,3,5,3,2))]
HUB = [-4,3,0]


def bearing(p=.075):
    """Opposed removable cheeks. Spring line follows a 32-facet journal."""
    a = [.57-p,.57+p]
    yield 'seat',cut_stock([-.86,-a[1],-a[0],*a,.86],[-.6,-.4,0],[-.6,-p,p,.6],
                           lambda i,j,k: not (j and k==1 and i in (1,3)))
    for s in (-1,1):
        angles = np.linspace(-pi/2,pi/2,17)
        zs = sorted([-.6,.6,-p,p,*list(.26*np.sin(angles))])
        m = cut_stock([0,.35,*a,.86],[0,.85],zs,
                      lambda i,j,k: i!=2 or not -p<=zs[k]<p)
        x,y,z = m.vertices.T
        mask = x==0
        x[mask] = np.interp(z[mask],.26*np.sin(angles),.26*np.cos(angles),left=0,right=0)
        yield 'cheek',m.apply_scale([s,1,1])
        yield 'drift',block(s*.57-p,s*.57+p,-.4,.98,-p,p)


def vane():
    yield 'shaft',rod([0,0,0],[0,2.75,0],.255)
    yield 'collar',rod([0,.85,0],[0,1.09,0],.41)
    yield 'boom',block(-3.35,5.9,2.75,3.25,-.23,.23)
    yield 'axle',rod([-4.6,3,0],[-3.35,3,0],.145)
    for s in (-1,1):
        for j in range(16):
            x = 1.5+.27*j
            m = block(x,x+.265,0,1,-.09,.09)
            m.vertices[:,1] = 3+s*(.25+m.vertices[:,1]*(m.vertices[:,0]-1)*.46)
            if s<0:
                m.invert()
            yield 'sun' if j in (3,4,10,11) else 'silk',m
    yield 'boss',sleeve(.68,.15,.48).apply_translation(HUB)
    for j in range(6):
        turn = trimesh.transformations.rotation_matrix(j*pi/3,[1,0,0])
        for k in range(9):
            y = .46+.24*k
            m = block(-.065,.065,y,y+.24,-.25,.25)
            x,v,z = m.vertices.T.copy()
            a = .8-.22*v
            m.vertices[:,0] = x*np.cos(a)-z*np.sin(a)
            m.vertices[:,2] = x*np.sin(a)+z*np.cos(a)
            yield 'gold' if k in (0,7) else 'wing',m.apply_transform(turn).apply_translation(HUB)


def face(y, entry):
    for x in range(-5,6,5):
        if x<5:
            yield 'post',block(x-.27,x+.27,y,y+4.8,-5.27,-4.73)
        yield from tokyo(x,y+4.8,-5, -1)
    yield 'keta',block(-5.4,5.4,y+5.44,y+5.84,-5.6,-5)
    for a,b in ([(-5.9,1),(4,5.9)] if entry else [(-5.9,5.9)]):
        yield 'rail',block(a,b,y+1,y+1.18,-5.94,-5.76)
    for j in range(47):
        x = (j-23)*.25
        if entry and 1<x<4:
            continue
        yield 'baluster',block(x-.05,x+.05,y,y+1,-5.9,-5.8)
    for x in (-2.5,2.5):
        yield 'amber',block(x-2.2,x+2.2,y+3,y+4.8,-5,-4.9)
        for j in range(-10,11):
            u = x+.21*j
            yield 'renji',block(u-.035,u+.035,y+3,y+4.8,-5.1,-5)
        if entry and x>0:
            continue
        for s in (-1,1):
            yield 'brace',rod([x, y+3,-5],[x+s*2.28,y+.12,-5],.12)


def tower(h):
    yield 'ishi',block(-6,6,-.9,0,-6,6)
    yield 'mast',block(-.6,.6,0,h-.6,-.6,.6)
    for y in range(0,h-6,6):
        for turn in range(4):
            entry = not y and turn in (1,3)
            for r,m in place(face(y,entry),0,0,turn):
                if entry and turn==3 and r!='post':
                    m.apply_scale([1,1,-1])
                yield r,m
        for j in range(40):
            z = -6+.3*j
            runs = [(-6,-.6),(.6,6)] if 18<=j<22 else [(-6,6)]
            if y and 9<=j<14:
                runs = [(-6,-2.5),(2.5,6)]
            for a,b in runs:
                yield 'board',block(a,b,y-.16,y,z,z+.3)
        top = y==h-12
        yield from sori(8,8,6.9 if top else 2.2,4 if top else 1.15,y+5,rows=20 if top else 7)
        if not top:
            for k in range(25):
                u = -2.5+.2*k
                yield 'tread',block(u,u+.2,y+.24*k+.15,y+.24*k+.24,-3.3,-1.8)
            for z in (-3.3,-1.8):
                yield 'stringer',rod([-2.5,y,z],[2.5,y+6,z],.115)
        if top:
            for turn in range(4):
                yield from place([('rim',block(-1.2,1.2,h-3,h-2.5,-1.2,-.6))],0,0,turn)
    for r,m in bearing():
        yield r,m.apply_translation([0,h,0])


def rotors():
    for axis in AXES:
        for r,m in vane():
            yield r,m.apply_translation(axis)


def members():
    for x,h,z in AXES:
        yield from place(tower(h),x,z)
        if x==44:
            continue
        for s in (-1,1):
            yield 'girder',block(x+6,x+16,-.7,-.16,2.5+s*1.15-.2,2.5+s*1.15+.2)
            yield 'rail',block(x+6,x+16,1,1.2,2.5+s*1.4-.1,2.5+s*1.4+.1)
        for j in range(40):
            u = x+6+.25*j
            yield 'board',block(u,u+.25,-.16,0,1,4)
            for s in (-1,1):
                yield 'baluster',block(u+.06,u+.19,0,1,2.5+s*1.4-.06,2.5+s*1.4+.06)
    yield from rotors()
