"""The Cantors' Circuit: freestanding inner triforium on four bridged spans."""
from math import pi, sin, cos
import numpy as np
from core.architectural_geometry import extrude_profile

WEST, EAST, DECK, X = -18., 16., 10.45, 3.55
TAG = dict(register='cantors')


def span(c, x, z, length, transverse, bay):
    # Alternating wedge beds; parallel rings carry both edges of the walk.
    a = length/2-.33
    rise = 2.65
    spring = DECK-.33-rise-.39
    for ring in (-1,1):
        for i in range(17):
            def point(j, outer):
                t = pi*j/17
                return ((a+.33*outer)*cos(t), spring+(rise+.39*outer)*sin(t))
            for fill in (False, True):
                if fill:
                    p,q = point(i,1),point(i+1,1)
                    poly = [p,(p[0],DECK-.33),(q[0],DECK-.33),q]
                else:
                    poly = [point(i,0),point(i,1),point(i+1,1),point(i+1,0)]
                if fill:
                    c.plate('wall_spandrel',poly,.52,x+(0 if transverse else ring*.26),0,
                            z+(ring*.26 if transverse else 0),0 if transverse else pi/2,**TAG)
                    continue
                m = extrude_profile(poly,.52)
                m.apply_translation([0,0,ring*.26])
                if not transverse:
                    m.apply_transform([[0,0,1,0],[0,1,0,0],[-1,0,0,0],[0,0,0,1]])
                c.mesh('nave_arcade',m.apply_translation([x,0,z]),
                       bay=bay,ring=ring,unit='keyed',index=i,**TAG)


def circuit(c):
    stations = [*np.linspace(WEST,c.cross-4.08,6),*np.linspace(c.cross+4.08,EAST,3)]
    for z in (WEST,EAST):
        span(c,0,z,2*X,True,('return',z))
        c.ashlar('floor',(0,DECK-.165,z),(5.5,.33,1.6),**TAG)
        for edge in (-1,1):
            if z == WEST and edge == 1:
                continue  # two stair mouths
            c.ashlar('sill',(0,DECK+.48,z+edge*.71),(5.5,.96,.18),**TAG)
    for side in (-1,1):
        x = X*side
        for z in stations:
            spring = DECK-.33-2.65-.39
            c.ashlar('nave_pier',(x,(c.b+spring-.44)/2,z),(.66,spring-.44-c.b,.66),**TAG)
            c.ashlar('pier_capital',(x,spring-.22,z),(1.14,.44,1.14),**TAG)
        c.ashlar('floor',(x,DECK-.165,-1),(1.6,.33,35.6),**TAG)
        edges = [(-18.8,16.8)]
        if c.song_school and side < 0:
            edges = [(-18.8,c.cross-.8),(c.cross+.8,16.8)]
        for a,b in edges:
            c.ashlar('sill',(side*4.26,DECK+.48,(a+b)/2),(.18,.96,b-a),**TAG)
        for j,(lo,hi) in enumerate(zip(stations,stations[1:])):
            span(c,x,(lo+hi)/2,hi-lo,False,(side,j))
        # Paired cusped lancets under a common archivolt, with a foil in the eye.
        u = side*2.86
        c.ashlar('sill',(u,DECK+.38,-1),(.22,.76,32.4),**TAG)
        for j in range(12):
            z = -17.2+(j+.5)*2.7
            c.arch('facade_gallery',u,DECK+.76,z,2.7,3.12,.22,.13,pi/2,**TAG)
            for k in (-1,1):
                c.arch('facade_gallery',u,DECK+.76,z+k*.61,1.22,2.18,.16,.105,pi/2,cusped=True,**TAG)
            c.foil('window_tracery',u,DECK+3.28,z,.414,angle=pi/2,radius=.066)
        rise = (DECK-c.b)/56
        for i in range(56):
            z = WEST+.8+(i+.5)*.29
            h = (55-i)*rise
            if i < 55:
                c.ashlar('wall_spandrel',(side*2.04,c.b+h/2,z),(1.42,h,.29),**TAG)
            c.add('approach_step',(side*2.04,c.b+h+rise/2,z),(1.42,rise,.29),step=i,**TAG)
            for edge in (-1,1):
                c.ashlar('sill',(side*(2.04+edge*.63),c.b+h+rise+.45,z),(.16,.9,.29),**TAG)


def clear(boxes):
    """Headroom and bearing at each rise and along both returns (world Y before crypt lift)."""
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    def route(x,z,y,w,d):
        mask = (lo[:,0]<x+w)&(hi[:,0]>x-w)&(lo[:,2]<z+d)&(hi[:,2]>z-d)
        return (not np.any(mask & (hi[:,1]>y+.001) & (lo[:,1]<y+2)) and
                np.any(mask & (abs(hi[:,1]-y)<.001)))
    for side in (-1,1):
        for i in range(56):
            if not route(side*2.04,WEST+.8+(i+.5)*.29,DECK-i*10/56,.39,.144):
                return False
        for z in np.linspace(WEST,EAST,86):
            if not route(side*X,z,DECK,.39,.201):
                return False
    return all(route(x,z,DECK,.2,.39) for x in np.linspace(-X,X,20) for z in (WEST,EAST))
