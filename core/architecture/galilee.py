"""The Miserere Galilee: a double stair wraps the west processional vault."""
from math import pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .cathedral import pointed_arc

WEST = -49.312
DECK = 8.05


def barrel(c, x, start, length, spring, radius, rise, flat=False):
    outer = pointed_arc(radius, rise, 11)
    for j in range(length*2):
        z = WEST+start+.25+.5*j
        rib = j%8 in (0,7)
        t = .64 if rib else .5
        inner = pointed_arc(radius-t, rise-t, 11)
        for i in range(21):
            a,b = i+int(i>10), i+1+int(i>=10)
            poly = np.vstack((outer[a:b+1],inner[a:b+1][::-1]))
            m = extrude_profile(poly,.5)
            m.apply_translation([x,spring,z])
            c.mesh('nave_arcade' if rib else 'vault_web',m,galilee_key=(x,spring,j,i))
        if flat:
            # Haunch packing transfers the terrace paving to the entire extrados.
            for a,b in zip(outer,outer[1:]):
                c.plate('wall_spandrel',[a,b,(b[0],rise),(a[0],rise)],.5,x,spring,z)
    if not flat:
        peak = 9.6 if radius==6 else 5.5
        for s in (-1,1):
            e = s*(radius+.3)
            edge = peak-abs(e)
            c.plate('nave_roof',[(0,peak),(e,edge),(e,edge-.3),(0,peak-.3)],
                    length+1.2,x,spring,WEST+start+length/2)
            # Continuous raised eave bears the pitch clear of the curved shell.
            c.ashlar('sill',(x+s*(radius-.125),spring+edge/2,WEST+start+length/2),
                     (.25,edge,length))
        for u in (start-.25,start+length+.25):
            c.plate('facade_gable',[(-radius,peak-radius-.3),(0,peak-.3),
                    (radius,peak-radius-.3)],.5,x,spring,WEST+u)


def porch(c):
    def wall(x,u,w,d,base,top,role='transept',**tags):
        c.ashlar(role,(x,(base+top)/2,WEST+u),(w,top-base,d),**tags)

    wall(0,10,12,20,0,.45,'foundation')
    for i in range(3):
        wall(0,-.7-.4*i,8,.4,0,.45-.15*i,'approach_step')
    barrel(c,0,0,20,3.65,3.5,4,True)
    wall(0,10,7,20,7.65,DECK,'floor')
    barrel(c,0,0,8,10.95,6,7)
    wall(0,-.25,12,.5,0,.45,'foundation')
    for side in (-1,1):
        wall(side*4.5,-.25,3,.5,.45,DECK)
    c.window('west_portal',0,.45,WEST-.25,6,7.6,.5,glazed=False)
    for j in (-1,0,1):
        c.window('facade_gallery',4*j,DECK,WEST-.25,4,6.2,.5,lights=3)
        c.arch('facade_gallery',4*j,DECK,WEST-.58,4,6.2,.16,.22,cusped=True)
    c.arch('facade_gallery',0,DECK,WEST+8.25,12,6.2,.5,.32,cusped=True)
    for half in np.split(np.insert(pointed_arc(6,3.1,8),8,[0,3.1],axis=0),2):
        c.plate('wall_spandrel',np.vstack((half,[np.sign(half[:,0].mean())*6,3.1])),.5,0,11.15,WEST+8.25)
    # Three graduated ranks over a cusped stone organ screen.
    wall(0,.95,6,.9,DECK,9.55,'sill')
    for k in range(-3,4):
        c.arch('facade_gallery',k*.84,DECK,WEST+1.49,.84,1.5,.18,.09,cusped=True)
        for i in range(-2,3):
            x = k*.84+i*.16
            h = 4.8-.76*abs(k)-.24*abs(i)
            c.stack_member('pier_shaft',x,9.55,WEST+1.2,.15,.15,h,'CYLINDER',pipe=(k,i))
    for s in (-1,1):
        # A through-bay at the foot of each flight admits penitents from the nave.
        for x in (3.25,5.75,6.25):
            start = 8 if x>6 else 0
            top = 3.65 if x!=5.75 else 8.05
            wall(s*x,(start+15)/2,.5,15-start,.45,top)
            wall(s*x,19.5,.5,1,.45,top)
            c.window('transept',s*x,.45,WEST+17,4,3.2,.5,pi/2,glazed=False)
            if top>4:
                wall(s*x,17,.5,4,3.65,top)
        wall(s*4.5,1,2,2,.45,DECK)
        wall(s*5.75,4,.5,8,DECK,10.95)
        wall(s*3.4,13.75,.2,12.5,DECK,9.05,'sill')
        wall(s*5.75,14.25,.5,11.5,DECK,9.05,'sill')

        for i in range(40):
            u = 14-(i+.5)*.3
            y = .45+i*.19
            if i:
                wall(s*4.5,u,2,.3,.45,y,'wall_spandrel')
            wall(s*4.5,u,2,.3,y,y+.19,'approach_step',loft_step=(s,i))
        # Two three-bay penitential chapels flank the stair cheeks.
        wall(s*9,14,6,12,0,.45,'foundation')
        barrel(c,s*9,8,12,3.65,3,4)
        for j in range(3):
            u = 10+4*j
            wall(s*11.75,u,.5,4,.45,1.1)
            c.window('aisle_window',s*11.75,1.1,WEST+u,4,2.55,.5,pi/2)
        for j in range(4):
            u = 8+4*j
            wall(s*12.5,u,1,.84,0,2.6,'porch_spur')
            wall(s*12.3,u,.6,.65,2.6,4.5,'porch_spur')
            c.profiled_prism('pinnacle',s*12.3,4.5,WEST+u,.6,.65,2.6)
        for u in (7.75,20.25):
            if u<8:
                wall(s*9,u,6,.5,0,.45,'foundation')
            wall(s*9,u,6,.5,.45,1.35)
            for k in (-1,0,1):
                c.window('aisle_window',s*9+2*k,1.35,WEST+u,2,4.5,.5)
        wall(s*9,9.7,2,.7,.45,1.35,'sill')
        wall(s*9,9.7,2.6,1,1.35,1.55,'pier_capital')
        for j in range(5):
            wall(s*10.9,11.6+j, .6,.98,.45,.9,'sill')
    wall(0,19.9,6.6,.2,DECK,9.05,'sill')


def faults(boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    def walk(x,u,y=.45):
        z = WEST+u
        mask = (hi[:,0]>x-.32)&(lo[:,0]<x+.32)&(hi[:,2]>z-.149)&(lo[:,2]<z+.149)
        if np.any(mask&(hi[:,1]>y+.001)&(lo[:,1]<y+2.05)) or not np.any(mask&(abs(hi[:,1]-y)<.001)):
            yield x,u,y
    for i in range(3):
        yield from walk(0,-.7-.4*i,.45-.15*i)
    for u in np.linspace(.1,19.9,80):
        yield from walk(0,u)
    for s in (-1,1):
        for x in np.linspace(0,9,31):
            yield from walk(s*x,17)
        for u in np.linspace(11,17,25):
            yield from walk(s*9,u)
        for u in np.linspace(14.16,17,12):
            yield from walk(s*4.5,u)
        for i in range(40):
            yield from walk(s*4.5,14-(i+.5)*.3,.45+(i+1)*.19)
        for x in np.linspace(0,4.5,16):
            yield from walk(s*x,1.85,DECK)
    for u in np.linspace(1.85,19.5,70):
        yield from walk(0,u,DECK)
