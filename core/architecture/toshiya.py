"""Tōshiya tournament: convert the thirty-three bay hall for long shooting.
Y up in metres. Target lifts take independent static positions above the deck.
"""
from math import pi
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, sori, mitesaki
from .sanjusangendo import members as hall, AXES


def rack():
    # Top-open slots in the spine meet bottom-open slots in nine fingers.
    yield 'foot', block(-1.45,1.45,1.2,1.34,-.34,.34)
    for x in (-1.32,1.32):
        yield 'stile', block(x-.08,x+.08,1.34,2.6,.02,.18)
    yield 'spine', block(-1.45,1.45,2.6,2.69,.02,.18)
    edge = -1.45
    for i in range(9):
        x = (i-4)*.28
        yield 'land', block(edge,x-.04,2.69,2.78,.02,.18)
        yield 'finger', block(x-.04,x+.04,2.69,2.78,-.26,.29)
        for a,b in ((-.26,.02),(.18,.29)):
            yield 'heel', block(x-.04,x+.04,2.6,2.69,a,b)
        edge = x+.04
    yield 'land', block(edge,1.45,2.69,2.78,.02,.18)
    for i in range(8):
        x = (i-3.5)*.28
        yield 'string', block(x-.005,x+.005,1.34,3.74,-.225,-.215)
        for j in range(16):
            y = 1.34+.15*j
            limb = block(x-.022,x+.022,y,y+.15,-.215,-.175)
            t = (limb.vertices[:,1]-1.34)/.15
            limb.vertices[:,2] += .195*np.sin(pi*t/16)
            yield 'grip' if j in (5,6) else 'bamboo', limb


def target(lift):
    if not 0 <= lift <= 3:
        raise ValueError('lift outside guide travel')
    for s in (-1,1):
        z = s*1.5
        yield 'guide', block(-.24,.24,1.2,7,z-.12,z+.12)
        for x in (-.24,.1):
            yield 'lip', block(x,x+.14,1.2,7,*sorted((s*1.22,s*1.38)))
        yield 'rope', block(-.025,.025,3.8+lift,7,s*1.1-.025,s*1.1+.025)
    yield 'head', block(-.34,.34,7,7.35,-1.8,1.8)
    yield 'slider', block(-.1,.1,1.2+lift,3.8+lift,-1.38,1.38)
    for j in range(7):
        disk = trimesh.creation.cylinder(radius=1.04-.15*j,height=.018,sections=64)
        disk.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
        yield ('bull' if j==6 else 'ink' if j%2 else 'rice'), disk.apply_translation([-.109-.018*j,2.5+lift,0])


def tower(lift=None):
    yield 'plinth',block(-13,10,0,1,-10,10)
    yield 'deck',block(-13,10,1,1.2,-10,10)
    if lift is not None:
        yield from place(target(lift),-10,0)
    base = 1.2
    for r,y in [(8,10),(6,17),(4,24)]:
        for s in (-1,1):
            for x in (-r,0,r):
                z = r*s
                yield 'column',block(x-.28,x+.28,base,y-2.5,z-.28,z+.28)
                yield from mitesaki(x,y-2.5,z,s)
            yield 'keta',block(-r-.45,r+.45,y-.7,y-.19,s*(r+1.8)-.22,s*(r+1.8)+.22)
            for axis in (0,1):
                def wall():
                    yield 'plaster',block(-r+.28,r-.28,base,base+1.6,r-.08,r+.08)
                    for j in range(1,6*r):
                        u = j/3-r
                        yield 'renji',block(u-.05,u+.05,base+1.6,y-2.5,r-.07,r+.07)
                if axis or base>2:
                    yield from place(wall(),0,0,axis+(2 if s<0 else 0))
        rise = 2 if r>4 else 6
        yield from sori(r+3,r+3,r+2 if r==4 else 3,rise,y,8)
        for s in (-1,1):
            yield 'lintel',block(-r,r,y-.7,y,r*s-.28,r*s+.28)
            yield 'girder',block(s*(r-1)-.22,s*(r-1)+.22,y,y+.45,-r,r)
            if r>4:
                for z in (-r+1,r-1):
                    yield 'strut',block(s*(r-1)-.22,s*(r-1)+.22,y+.45,y+rise,z-.22,z+.22)
        if r==4:
            yield 'tie',block(-3.3,3.3,y+.45,y+.9,-.28,.28)
            yield 'king',block(-.25,.25,y+.9,y+rise,-.25,.25)
            r = 1
        base = y+rise
        yield 'deck',block(-r,r,base,base+.35,-r,r)
        base += .35
    yield 'spire',block(-.26,.26,base,base+3,-.26,.26)


def members(west=3,east=0):
    yield from hall()
    for a,b in zip(AXES,AXES[1:]):
        if abs(a+b)>10:
            yield from place(rack(),(a+b)/2,-6.4)
    for s,lift in ((-1,west),(1,east)):
        yield from place(tower(lift),73*s,-10,2 if s<0 else 0)
