"""Seven radial confessiones around a polygonal barrel-vaulted walk."""
from math import cos, sin, pi

import numpy as np
import trimesh

from .crypt import FLOOR, SPRING


HALF = pi/14


def shrine_walk(c):
    tag = dict(register='reliquary')
    origin = c.cross+12.5
    rise = (c.b-FLOOR)/25
    for side in (-1, 1):
        x = side*8.1
        for i in range(25):
            z = c.cross+3.4+(i+.5)*.27
            if i < 24:
                h = (24-i)*rise
                c.ashlar('wall_spandrel',(x,FLOOR+h/2,z),(1.8,h,.27),**tag)
            c.add('approach_step',(x,FLOOR+(24.5-i)*rise,z),(1.8,rise,.27),flight=side,step=i,**tag)
        for u,z,w,d in [(8.1,10.825,1.8,1.35),(6.85,10.35,.7,2.3)]:
            c.ashlar('floor',(side*u,FLOOR-.15,c.cross+z),(w,.3,d),**tag)
        for u,z,w,d in [(9.25,7.4,.5,8.2),(8.1,12,1.8,1),(1.2,12.75,2.4,.5)]:
            c.ashlar('wall_spandrel',(side*u,FLOOR/2,c.cross+z),(w,-FLOOR,d),**tag)

    for bay in range(7):
        a = (2*bay+1)*HALF

        def point(r,t,y):
            # t is fractional distance from facet centre to its mitre.
            u,v = r*cos(HALF),r*t*sin(HALF)
            return (u*cos(a)-v*sin(a),y,origin+u*sin(a)+v*cos(a))

        def stone(role,vertices,**kw):
            c.mesh(role,trimesh.convex.convex_hull(vertices),bay=bay,**kw,**tag)

        def block(role,radii,ts,ys,**kw):
            stone(role,[point(r,t,y) for r in radii for t in ts for y in ys],**kw)

        for j in range(6):
            for k in range(4):
                block('floor',(3+j,4+j),(-1+k/2,-.5+k/2),(FLOOR-.3,FLOOR))
        for k in range(9):
            bed = (FLOOR+k*.45,FLOOR+(k+1)*.45)
            block('wall_spandrel',(2.5,3),(-1,1),bed)
            for j in range(3):
                block('wall_spandrel',(9,9.5),(-1+j*2/3,-1+(j+1)*2/3),bed)
                for s in (-1,1):
                    block('nave_pier',(6+j,7+j),(.76*s,s),bed)

        # Three transverse rings per facet and three flaring rings per shrine.
        for j in range(3):
            for i in range(13):
                ends = (i*pi/13,(i+1)*pi/13)
                for radial in (False,True):
                    vertices = []
                    for b in ends:
                        for outer in (0,1):
                            h = SPRING+(1.45+.29*outer)*sin(b)
                            for edge in (j,j+1):
                                if radial:
                                    vertices.append(point(6+edge,.76*cos(b),h))
                                else:
                                    vertices.append(point(4.5+1.5*cos(b),-1+edge*2/3,h))
                    stone('vault_rib' if i==6 else 'vault_web',vertices,
                          ring=(radial,j),unit=i)
        # Stepped mensa, jewel case and a pitched lid.
        for r,t,y,h,role in [( .52,.45,FLOOR,.2,'floor'),(.36,.32,FLOOR+.2,.6,'nave_pier'),
                             (.47,.43,FLOOR+.8,.15,'pier_capital'),(.27,.29,FLOOR+.95,.39,'west_portal')]:
            block(role,(8.3-r,8.3+r),(-t,t),(y,y+h),altar=True)
        stone('vault_rib',[point(r,t,FLOOR+h) for r,h in [(8,1.34),(8.6,1.34),(8.3,1.64)]
                           for t in (-.32,.32)],lid=True)


def procession(c, boxes):
    """Sample the continuous stair–crypt–shrine route against exported bounds."""
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    paths = []
    for s in (-1,1):
        paths.extend((s*8.1,3.4+(i+.5)*.27,FLOOR+(25-max(i,0))*(c.b-FLOOR)/25)
                     for i in range(-1,26))
        paths.extend((s*x,10.35,FLOOR) for x in np.linspace(4,8.1,22))
        paths.extend((s*4,z,FLOOR) for z in np.linspace(10.35,12.5,12))
    paths.extend((4*cos(a),12.5+4*sin(a),FLOOR) for a in np.linspace(0,pi,81))
    for bay in range(7):
        a = (2*bay+1)*HALF
        paths.extend((r*cos(a),12.5+r*sin(a),FLOOR) for r in np.linspace(4,6.55,17))
    for x,z,y in paths:
        z += c.cross
        lane = (lo[:,0]<x+.23)&(hi[:,0]>x-.23)&(lo[:,2]<z+.12)&(hi[:,2]>z-.12)
        if not (lane & (abs(hi[:,1]-y)<1e-4)).any() or (lane & (lo[:,1]<y+2)&(hi[:,1]>y+1e-4)).any():
            return False
    return True
