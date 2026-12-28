"""Schola Cantorum: a stone choir school reached on two levels from the north arm."""
from math import pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .cathedral import pointed_arc
from .high_walk import DECK, span


def doorway(c,x):
    z = c.cross
    c.ashlar('transept',(x,9.81,z),(c.t,.62,c.cross_width))
    for s in (-1,1):
        c.ashlar('transept',(x,12.06,z+s*2.64),(c.t,3.88,2.88))
    c.window('transept',x,DECK,z,2.4,14-DECK,c.t,pi/2,glazed=False)
    c.window('transept',x,14,z,c.cross_width,c.eave-14,c.t,pi/2,lights=4)


def crossing(c):
    z = c.cross
    c.ashlar('foundation',(-19.16,.225,z),(5.68,.45,3.6))
    posts = [-22,-16.4,-10.4,-4.35]
    for j,(a,b) in enumerate(zip(posts,posts[1:])):
        span(c,(a+b)/2,z,b-a,True,('school',j))
        c.ashlar('floor',((a+b)/2,DECK-.165,z),(b-a,.33,2))
        for s in (-1,1):
            c.ashlar('sill',((a+b)/2,DECK+.5,z+s*.91),(b-a,1,.18))
            for x in (a,b):
                # Two half-piers meet under each shared springing.
                u = x+(.165 if x==a else -.165)
                c.ashlar('porch_spur',(u,3.545,z+s*.79),(.33,6.19,.5))
                c.ashlar('pier_capital',(u,6.86,z+s*.52),(.33,.44,1.04))


def vault(c):
    # The central stone straddles both arcs; transverse orders project at bay joints.
    outer = pointed_arc(5,6.5,13)
    for j in range(40):
        rib = j%8 in (0,7)
        inner = pointed_arc(4.26 if rib else 4.5,5.76 if rib else 6,13)
        for i in range(25):
            a,b = i+int(i>12),i+1+int(i>=12)
            poly = np.vstack((outer[a:b+1],inner[a:b+1][::-1]))
            mesh = extrude_profile(poly,.5)
            mesh.apply_transform([[0,0,1,-41.75+j*.5],[0,1,0,13],[-1,0,0,c.cross],[0,0,0,1]])
            c.mesh('nave_arcade' if rib else 'vault_web',mesh,song_vault=(j,i))
    for s in (-1,1):
        c.plate('nave_roof',[(0,23.7),(s*5.5,13.7),(s*5.5,13.35),(0,23.35)],21,-32,0,c.cross,pi/2)
    for x in (-42.3,-21.7):
        c.plate('facade_gable',[(-5,13),(5,13),(5,14.25),(0,23.32),(-5,14.25)],.6,x,0,c.cross,pi/2)


def school(c):
    z = c.cross
    crossing(c)
    c.ashlar('foundation',(-32.3,.225,z),(20.6,.45,10))
    vault(c)
    for s in (-1,1):
        for j in range(5):
            x = -40+4*j
            c.ashlar('transept',(x,2.225,z+s*4.75),(4,3.55,.5))
            c.window('transept',x,4,z+s*4.75,4,9,.5,lights=3)
            c.ashlar('sill',(x,13.52,z+s*4.87),(4,1.04,.26))
        for j in range(6):
            x = -42+4*j
            for k in range(3):
                d = 1.65-.5*k
                c.ashlar('porch_spur',(x,2.2+4.4*k,z+s*(5+d/2)),(.84,4.4,d))
            c.profiled_prism('pinnacle',x,13.2,z+s*5.325,.65,.65,2.9)
        for i in range(16):
            x = -39.5+i
            c.ashlar('sill',(x,.71,z+s*1.93),(.99,.52,.65),stall=(s,i))
            c.ashlar('facade_gallery',(x,1.36,z+s*2.33),(.99,1.82,.15))
            c.arch('facade_gallery',x,1,z+s*2.2,1,1.26,.11,.08,cusped=True)
            c.ashlar('sill',(x,1.04,z+s*1.31),(.99,1.18,.16))
        c.ashlar('transept',(-22.3,5.285,z+s*3.25),(.6,9.67,3.5))
    c.ashlar('transept',(-42.3,1.225,z),(.6,1.55,10))
    c.window('transept',-42.3,2,z,10,11,.6,pi/2,lights=5)
    c.ashlar('transept',(-22.3,11.725,z-3.25),(.6,2.55,3.5))
    c.ashlar('transept',(-22.3,11.725,z+3.25),(.6,2.55,3.5))
    c.window('transept',-22.3,.45,z,3,6,.6,pi/2,glazed=False)
    c.ashlar('transept',(-22.3,8.285,z),(.6,3.67,3))
    c.ashlar('floor',(-22.88,10.285,z),(1.76,.33,3))
    c.ashlar('floor',(-22.88,10.285,z+3),(1.76,.33,3))
    c.ashlar('sill',(-22.88,10.95,z-1.4),(1.76,1,.2))
    c.ashlar('sill',(-23.18,10.95,z+4.4),(1.16,1,.2))
    c.ashlar('floor',(-22.3,10.285,z-3.25),(.6,.33,3.5))
    c.ashlar('floor',(-22.3,10.285,z+4.75),(.6,.33,.5))
    c.ashlar('sill',(-23.66,10.95,z+.6),(.2,1,3.8))
    rise = 10/56
    for i in range(56):
        x = -40+(i+.5)*.29
        y = .45+i*rise
        if i:
            c.ashlar('wall_spandrel',(x,(y+.45)/2,z+3.5),(.29,y-.45,1.9))
        c.ashlar('approach_step',(x,y+rise/2,z+3.5),(.29,rise,1.9),song_step=i)
        c.ashlar('sill',(x,y+rise+.5,z+2.65),(.29,1,.2))


def faults(boxes,z):
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    def walk(x,u,y,w=.16,d=.36):
        mask = (lo[:,0]<x+w)&(hi[:,0]>x-w)&(lo[:,2]<z+u+d)&(hi[:,2]>z+u-d)
        if np.any(mask & (hi[:,1]>y+.001)&(lo[:,1]<y+2.05)) or not np.any(mask & (abs(hi[:,1]-y)<.001)):
            yield x,u,y
    for x in np.linspace(-41,-14.5,90):
        yield from walk(x,0,.45)
    for u in np.linspace(0,3.5,13):
        yield from walk(-41,u,.45,.42,.16)
        yield from walk(-23.08,u,DECK,.42,.16)
    for x in np.linspace(-40.9,-40.16,4):
        yield from walk(x,3.5,.45)
    for i in range(56):
        yield from walk(-40+(i+.5)*.29,3.5,.45+(i+1)*10/56,.144)
    for x in np.linspace(-23.58,-23.08,4):
        yield from walk(x,3.5,DECK)
    for x in np.linspace(-23.08,-3.55,70):
        yield from walk(x,0,DECK)
