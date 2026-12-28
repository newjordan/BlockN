"""Judgment porch: two superposed stone barrels on the south transept."""
from math import pi, sin, cos
import numpy as np
from core.architectural_geometry import extrude_profile

START, END, DECK = 16.32, 28.32, 7.45


def barrel(c, spring):
    def point(i, outer):
        r = 3 + .4*outer
        return r*cos(i*pi/21), spring+r*sin(i*pi/21)

    for i in range(21):
        a,b = point(i,1),point(i+1,1)
        for j in range(24):
            x = START + .25 + j*.5
            m = extrude_profile([point(i,0),a,b,point(i+1,0)], .5)
            m.apply_transform([[0,0,1,x],[0,1,0,0],[-1,0,0,c.cross],[0,0,0,1]])
            c.mesh('vault_web',m,register='judgment',spring=spring,ring=j,wedge=i)
            if i != 10:
                top = point(10,1)[1]
                c.plate('wall_spandrel',[a,(a[0],top),(b[0],top),b],.5,x,0,c.cross,pi/2)
    top = point(10,1)[1]
    c.ashlar('floor', (22.32,(top+spring+3.8)/2,c.cross),(12,spring+3.8-top,7.6))


def relief(c):
    z = c.cross
    c.ashlar('west_portal',(28.07,3.35,z),(.5,.6,6))
    for i in range(21):
        a,b = i*pi/21,(i+1)*pi/21
        u,v = 3*cos(a),3*cos(b)
        c.plate('portal_gable',[(u,0),(u,3*sin(a)),(v,3*sin(b)),(v,0)],.34,28.15,3.65,z,pi/2)
    # Enthroned judge in a mandorla; the rising and the fallen below.
    def carve(points, depth=.23):
        c.plate('facade_gallery',points,depth,END+depth/2,0,z,-pi/2)

    def figure(u,y,s,fallen=False):
        def body(points,depth):
            carve([(u+s*x,y+s*(1-h if fallen else h)) for x,h in points],depth)
        body([(-.28,0),(.28,0),(.13,.7),(-.13,.7)],.25)
        body([(.15*cos(t),.85+.15*sin(t)) for t in np.arange(8)*pi/4],.28)
        for side in (-1,1):
            body([(side*x,h) for x,h in [(.1,.49),(.41,.77),(.38,.86),(.1,.68)]],.19)

    figure(0,4.05,1.9)
    c.rib('rose_tracery',[[28.38,5+1.37*sin(t),z+1.04*cos(t)]
                          for t in np.arange(32)*pi/16],.075,closed=True)
    for sign in (-1,1):
        for j in range(3):
            figure(sign*(1.36+.56*j),3.67,.65,sign==1)
        figure(sign*1.58,4.48,1.04)
        c.molded_shaft('pier_shaft',28.53,.45,z+sign*3.4,3.2,.19)
    c.arch('west_portal',28.46,.45,z,7.6,7,.28,.28,pi/2)


def porch(c):
    z = c.cross
    c.ashlar('foundation',(22.92,.225,z),(13.2,.45,7.6))
    for j in range(3):
        c.ashlar('approach_step',(29.72+j*.4,.075*(3-j),z),(.4,.15*(3-j),7.6))
    # Return cheeks to the transept face, leaving the recessed lights free.
    for side in (-1,1):
        c.ashlar("transept",(16.112,7.25,z+side*3.27),(.416,13.6,.54))
    c.ashlar("floor",(16.112,14.25,z),(.416,.4,7.08))
    c.ashlar("sill",(16.42,DECK+.45,z+4.7),(.2,.9,1.4))
    for spring in (3.65,10.65):
        barrel(c,spring)
        for side in (-1,1):
            door = spring>4 and side==1
            c.ashlar('transept',(23.32 if door else 22.32,spring-1.6,z+side*3.4),
                     (10 if door else 12,3.2,.8))
            if door:
                c.ashlar('transept',(17.32,10.3,z+3.4),(2,.7,.8))
            for j in range(int(door),6):
                c.arch('facade_gallery',17.32+2*j,spring-3.2,z+side*2.89,2,3.2,.22,.16,cusped=True)
            c.ashlar('transept',(22.32,spring+1.7*cos(pi/42),z+side*3.6),(12,3.4*cos(pi/42),.4))
            if spring < 4:
                continue
            c.ashlar('sill',(22.32,14.9,z+side*3.6),(12,.9,.4))
            if side == 1:
                continue
            for j in range(5):
                x = 16.82+j*2.75
                c.ashlar('porch_spur',(x,3.725,z-4.24),(1,7.45,.88))
                c.ashlar('porch_spur',(x,10.95,z+side*4.06),(.8,7,.52))
                c.profiled_prism('pinnacle',x,14.45,z+side*4.06,.78,.52,.8)
    # End diaphragms and the treasury's recessed arcaded shrine.
    for x in (16.62,28.02):
        c.ashlar('transept',(x,9.05,z),(.6,3.2,6))
        for j in range(21):
            a,b = j*pi/21,(j+1)*pi/21
            c.plate('transept',[(3*cos(a),0),(3*cos(a),3*sin(a)),
                                (3*cos(b),3*sin(b)),(3*cos(b),0)],.6,x,10.65,z,pi/2)
    for j in range(-2,3):
        u = z+j*1.08
        c.ashlar('sill',(27.22,7.92,u),(1,.94,1.08))
        c.arch('facade_gallery',26.85,8.39,u,1.08,2.8,.26,.13,pi/2,cusped=True)
        c.profiled_prism('vault_boss',27.28,8.39,u,.54,.68,.67,[(0,1),(.55,1),(1,.42)])
    relief(c)
    c.ashlar('foundation',(17.32,DECK/2,z+4.7),(2,DECK,1.8))
    c.ashlar('sill',(17.32,DECK+.45,z+5.5),(2,.9,.2))
    rise = DECK/40
    for i in range(40):
        x = 18.46+.28*i
        h = rise*(39-i)
        if i<39:
            c.ashlar('foundation',(x,h/2,z+4.7),(.28,h,1.8))
        c.ashlar('approach_step',(x,h+rise/2,z+4.7),(.28,rise,1.8),treasury_step=i)
        c.ashlar('sill',(x,h+rise+.45,z+5.5),(.28,.9,.2))


def clear(boxes, z=5.7024):
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    def walk(x,y,u,w=.12,d=.35):
        mask = (lo[:,0]<x+w)&(hi[:,0]>x-w)&(lo[:,2]<z+u+d)&(hi[:,2]>z+u-d)
        return (np.any(mask & (abs(hi[:,1]-y)<.001)) and
                not np.any(mask & (hi[:,1]>y+.001)&(lo[:,1]<y+2.1)))
    return (all(walk(18.46+.28*i,DECK*(40-i)/40,4.7,.139) for i in range(40)) and
            all(walk(17.32,DECK,u,.35,.12) for u in np.linspace(0,4.7,22)) and
            all(walk(x,DECK,0) for x in np.linspace(17.32,26,40)) and
            all(walk(x,.45,0) for x in np.linspace(16.45,29.5,58)) and
            all(walk(29.72+.4*i,.15*(3-i),0,.19) for i in range(3)))
