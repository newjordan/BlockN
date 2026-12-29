"""La Verrière: a high glazing walk over a low processional bridge."""
from math import pi, sin, cos
import numpy as np
from .galilee import barrel, WEST
from .stone_routes import blocked

HIGH = 15.75


def extend(c, threshold, throat):
    def bed(key,x,z,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,z),(w,h,d),vitrail=key)

    def panel(x,z,y,key):
        # Paired annuli of ruby and blue quarries set in radial lead cames.
        for j in range(3):
            r = .06+.28*j
            for i in range(16):
                poly = [(a*cos(b*pi/8),a*sin(b*pi/8)) for a,b in
                        [(r,i),(r+.28,i),(r+.28,i+1),(r,i+1)]]
                c.plate('glazing' if (i+j)%2 else 'vault_boss',poly,.12,x,y,z,
                        quarry=(key,j,i))
        for i in range(16):
            a = i*pi/8
            c.rib('ridge',[(x,y,z),(x+.94*cos(a),y+.94*sin(a),z)],.038)
        c.rib('pier_capital',[(x+.91*cos(i*pi/8),y+.91*sin(i*pi/8),z)
                              for i in range(16)],.09,closed=True)

    bed('link',0,33.5,0,4,1,.45,'floor')
    bed('cap',0,(34+threshold)/2,6.45,2*throat,34-threshold,.4,'aisle_roof')
    for s in (-1,1):
        bed('return',s*(throat-.2),(34+threshold)/2,.45,.4,34-threshold,6)
    barrel(c,0,34-WEST,24,-5,4,5,flat=True)
    bed('low',0,46,0,10,24,.45,'floor')
    barrel(c,0,34-WEST,16,10,4,5,flat=True)
    bed('high',0,42,15,9,16,.75,'floor')
    bed('nose',0,29.25,15,2.6,9.5,.75,'floor')
    for s in (-1,1):
        bed('guard',1.21*s,29.25,HIGH,.18,9.5,.92,'pier_capital')
        c.rib('flying_buttress',[(s,15,25),(s,14.6,29),(s,12.2,32),(s,8,34)],.32)
        bed('seat',s,34,.45,.82,.85,14.55)
        bed('foot',s*4.38,46,-11,1.5,24,11)
        for z in range(34,59,4):
            bed('spur',s*4.4,z,0,1.35,1.22,23)
            c.spire(s*4.4,23,z,1.58,6,'pinnacle')
            if z<58:
                for y,h in ((.45,9.55),(10,5),(HIGH,7.25)):
                    c.window('nave_arcade',s*4,y,z+2,4,h,.72,pi/2,glazed=False)
        bed('saddle',s*4,46,15,.85,24,.75)
        bed('shelf',s*3,54,15,2,8,.75,'floor')
        bed("stop",s*3,57.2,HIGH,2,.25,1,"pier_capital")
        bed('rail',s*4,46,HIGH,.52,24,.93,'pier_capital')
    barrel(c,0,34-WEST,24,23,4,5,flat=True)
    bed('lead',0,46,28,9,24,.35,'aisle_roof')
    # The opening through the upper deck is four metres across. Two falls
    # lift the frame at its ends, leaving the glazed disc free of compression.
    c.rib('ridge',[(-4,21,54),(4,21,54)],.21)
    for s in (-1,1):
        x = 1.18*s
        c.rib('vault_boss',[(x,21,54),(x,10.8,54)],.075,fall=s)
        bed(('stile',s),x,54,8.5,.21,.4,2.3,'ridge')
        bed("clamp",s*1.02,54,9.46,.36,.4,.36,"pier_capital")
        bed('drum',x,54,20.55,.7,.9,.9,'pier_capital')
        bed('bearing',s*3.65,54,HIGH,.68,.85,5.25)
    for y in (8.4,10.65):
        bed('sling',0,54,y,2.65,.48,.22,'ridge')
    panel(0,54,9.64,'lift')

    # Full-scale cartoons and finished roundels share each light bay.
    bed('hall',0,70,-11,15,24,11.45,'floor')
    barrel(c,0,58-WEST,24,13,6,8)
    for z in (58,82):
        c.window('nave_arcade',0,.45,z,12,12.55,.8,glazed=False)
        c.rose_wall(0,13,z,12,9.6)
    for s in (-1,1):
        for z in range(58,83,4):
            bed('pier',6.45*s,z,.45,1.85,1.35,14)
            c.spire(s*6.45,14.45,z,2,8,'pinnacle')
            if z==82:
                break
            c.window('clerestory_frame',6*s,.45,z+2,4,12.55,.64,pi/2,lights=3)
            x = s*3.65
            for u in (-1,1):
                bed('leg',x+u,z+2,.45,.3,1.25,.92)
            bed('cartoon',x,z+2,1.37,3,1.65,.22,'sill')
            bed("easel",x,z+2,1.59,1.2,.34,.21,"ridge")
            panel(x,z+2,2.58,(s,z))
    # Three lehr terraces; each oven has a keyed tunnel, hearth, flue and cap.
    for j in range(3):
        z,y = 82+j*12,.45-2*j
        for i in range(10):
            bed(('step',j,i),0,z+.2+.4*i,-11,5,.4,11+y-.2*(i+1),'floor')
        bed(('yard',j),0,z+8,-11,30,8,9+y,'floor')
        for s in (-1,1):
            for k in range(2):
                x = s*(5+6*k)
                barrel(c,x,z+5-WEST,6,y+.3,2,2.4,flat=True)
                for u in (-1,1):
                    bed('cheek',x+u*1.96,z+8,y-2,.65,6,2.3)
                bed('hearth',x,z+8,y-2,3.32,6,.48,'vault_boss')
                bed('back',x,z+10.7,y-2,3.8,.6,2.3)
                for n in range(4):
                    bed('shelf',x,z+8,y-1.52+.45*n,3.35,4.9,.15,'ridge')
                for n in range(4):
                    w = 2.6-.36*n
                    h = 4-k*.7
                    b = y+2.7+n*h
                    for u in (-1,1):
                        bed('flue',x+u*(w-.32)/2,z+9,b,.32,w,h)
                        bed('flue',x,z+9+u*(w-.32)/2,b,w-.64,.32,h)
                        bed("belt",x+u*w/2,z+9,b+h-.22,.42,w+.42,.22,"pier_capital")
                        bed("belt",x,z+9+u*w/2,b+h-.22,w-.42,.42,.22,"pier_capital")


def route():
    for z in np.arange(33,82,.25):
        yield 0,z,.45
    for z in np.arange(24.75,50,.25):
        yield 0,z,HIGH
    for s in (-1,1):
        for x in np.arange(.25,3.1,.25):
            yield s*x,48,HIGH
        for z in np.arange(48,57,.25):
            yield s*3,z,HIGH
    for j in range(3):
        z = 82+12*j
        for i in range(10):
            yield 0,z+.2+.4*i,.45-2*j-.2*(i+1)
        for a in np.arange(4,12,.25):
            yield 0,z+a,-1.55-2*j
        for x in np.arange(-12,12.1,.25):
            yield x,z+4.5,-1.55-2*j


def faults(tri):
    yield from blocked(tri[tri[:,:,2].max(1)>24]+[0,11,0],
                       ((x,z,y+11) for x,z,y in route()))
