"""Aizu fantasy rice treasury. Twin cart ramps wind around eight bin floors."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .kigumi import _U, _V, _W, solid, block

ANGLE = pi/16


def turn(parts, i):
    rot = trimesh.transformations.rotation_matrix(-ANGLE*i,[0,1,0])
    for role,m in parts:
        yield role,m.apply_transform(rot)


def chord(a,b,y,h,rise=0,start=0,end=1):
    r = a+(b-a)*_U
    t = start+(end-start)*_W
    return solid(np.column_stack((r*(1+t*(cos(ANGLE)-1)),y+h*_V+t*rise,r*t*sin(ANGLE))))


def frame(y,foot):
    # Split post cheeks around the joist. A tusk beyond each post locks
    # the projecting end; its top and bottom lands remain full length.
    yield 'joist',block(5.75,10.25,y-.58,y-.18,-.12,.12)
    for r,s in ((6,-1),(10,1)):
        yield 'mast',block(r-.25,r+.25,foot,y-.58,-.25,.25)
        for z in (-.25,.12):
            yield 'fork',block(r-.25,r+.25,y-.58,y-.18,z,z+.13)
        a,b = sorted((r+s*.25,r+s*.65))
        c,d = sorted((r+s*.39,r+s*.65))
        for h in (y-.58,y-.28):
            yield 'land',block(a,b,h,h+.1,-.12,.12)
        yield 'nose',block(c,d,y-.48,y-.28,-.12,.12)
        yield 'tusk',block(*sorted((r+s*.25,r+s*.39)),y-.48,y-.28,-.39,.39)
    # Two bevel strips follow the incoming and outgoing deck pitches.
    for side in (-1,1):
        t = .045*(_W if side>0 else _W-1)
        r = 6.25+3.5*_U
        yield 'bevel',solid(np.column_stack((r*(1+abs(t)*(cos(ANGLE)-1)),
                        y-.18+_V*(.06+.25*t),r*t*sin(ANGLE))))


def bay(i):
    y = 1+i*.25
    for j in range(14):
        yield 'board',chord(6.25+j*.25,6.5+j*.25,y-.12,.12,.25)
    for r in (6.36,9.64):
        if (r>8 and i==0) or (r<8 and i%16==0):
            a,b = (9.75,11.8) if r>8 else (5.25,6.25)
            yield 'landing',chord(a,b,y-.12,.12,.25,.23,.77)
            if r>8:
                base = chord(a,b,0,y-.12,0,.23,.77)
                base.vertices[:,1] += _V*.25*(.23+.54*_W)
                yield 'ishi',base
                for j in range(6):
                    step = chord(b+j*.36,b+.36+j*.36,0,y-.16*(j+1),0,.23,.77)
                    step.vertices[:,1] += _V*.25*(.23+.54*_W)
                    yield 'tread',step
            continue
        for j in range(5):
            yield 'pale',chord(r-.04,r+.04,y,.98,.25,j/5,j/5+.04)
        for h in (.42,.98):
            yield 'rail',chord(r-.07,r+.07,y+h,.1,.25)
    if i==127:
        yield 'stop',chord(6.25,9.75,y+.25,1,0,.97,1)


def bins(i):
    for k in range(8):
        y = 1+k*4
        yield 'floor',chord(.6,5.25,y-.24,.24)
        yield 'partition',chord(.8,5.25,y,3.76,0,0,.08)
        for j in range(16):
            if i%16 or j>=10:
                yield 'stave',chord(5.02,5.25,y+j*.235,.235)
        for j in range(4):
            yield 'hoop',chord(5.25,5.35,y+2.55+j*.35,.09)
        if k==0:
            yield 'ishi',chord(.6,5.25,0,.76)
    yield 'floor',chord(.6,5.25,32.76,.24)


def crown():
    for r,top in ((6,38.6),(10,36.6)):
        yield 'keta',chord(r-.25,r+.25,top-.4,.4)
    for a,b,h,k in ((.5,6,43,38.6),(6,10,38.6,36.6),(10,13,36.6,36)):
        for j in range(6):
            for role,lo,depth,width in [('taruki',0,.26,.45),('kawara',.26,.16,1)]:
                m = chord(a,b,h+lo,depth,0,j/6,(j+width)/6)
                m.vertices[:,1] += (k-h)*_U
                yield role,m
    yield 'fascia',chord(13,13.14,35.83,.59)
    yield 'cap',chord(.06,.5,43,.55)


def members():
    for i in range(32):
        for r in (6,10):
            yield from turn([('pad',block(r-.36,r+.36,0,.25,-.36,.36))],i)
        foot = .25
        for j in range(i%16,128,16):
            y = 1+j*.25
            yield from turn(frame(y,foot),i)
            yield from turn(bay(j),i)
            foot = y-.18
        if i%16==0:
            yield from turn(frame(33,foot),i)
            foot = 32.82
        for r,head in ((6,38.2),(10,36.2)):
            yield from turn([('mast',block(r-.25,r+.25,foot,head,-.25,.25))],i)
        yield from turn(bins(i),i)
        yield from turn(crown(),i)
