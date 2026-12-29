"""Saint-Éloi: high circuit and three shrine bridges over the silver road."""
from math import pi
import numpy as np
from .galilee import barrel, WEST
from .stone_routes import blocked

HIGH = 15.75
AXES = (-12, 0, 12)


def extend(c, threshold, throat):
    def bed(key,x,z,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,z),(w,h,d),orfevre=key)

    bed('link',0,33.5,0,4,1,.45,'floor')
    bed('cap',0,(34+threshold)/2,6.45,2*throat,34-threshold,.4,'aisle_roof')
    bed('nose',0,29.25,15,2.6,9.5,.75,'floor')
    for s in (-1,1):
        bed('return',s*(throat-.2),(34+threshold)/2,.45,.4,34-threshold,6)
        bed('rail',1.21*s,29.25,HIGH,.18,9.5,.92,'pier_capital')
        c.rib('flying_buttress',[(s,15,25),(s,14.6,29),(s,12.2,32),(s,8,34)],.32)
        bed('seat',s,34,.45,.82,.85,14.55)
    # A hollow cloister on two registers; leave the east edge open at each bridge.
    bed('road',0,50,-.25,6,32,.7,'floor')
    for z in (36,44):
        bed(('cross',z),0,z,15,28,4,.75,'floor')
        for u in (-1,1):
            for x in range(-12,13,4):
                for y in (.45,7.725):
                    c.window('nave_arcade',x,y,z+u*1.7,4,7.275,.6,glazed=False)
                if (abs(x)!=12 or (z==36 and u==-1)) and not (x==0 and (z-40)*u>0):
                    bed('rail',x,z+u*1.88,HIGH,4,.24,1,'pier_capital')
            bed('base',u*8,z,-11,10,4,11.45)
        bed('base',0,z,-11,6,4,10.75)
    for s in (-1,1):
        x = s*12
        bed(('return',s),x,40,15,4,4,.75,'floor')
        for z in (36,44):
            bed('rail',s*13.88,z,HIGH,.24,4,1,'pier_capital')
        for u in (-1,1):
            bed('rail',x+u*1.88,40,HIGH,.24,4,1,'pier_capital')
            bed('base',x+u*1.7,40,-11,.6,4,11.45)
            for y in (.45,7.725):
                c.window('nave_arcade',x+u*1.7,y,40,4,7.275,.6,pi/2,glazed=False)
    for x in AXES:
        barrel(c,x,46-WEST,20,11,2,4,flat=True)
        bed(('bridge',x),x,56,15,4,20,.75,'floor')
        for s in (-1,1):
            a = x+s*1.76
            bed('base',a,56,-11,.8,20,11.45 if x else 10.75)
            bed('rail',a,56,HIGH,.38,20,.86,'pier_capital')
            for z in range(48,66,4):
                c.window('nave_arcade',a,.45,z,4,10.55,.68,pi/2,glazed=False)
                c.arch('rose_tracery',a,HIGH+.86,z,4,4,.36,.22,pi/2,cusped=True)
                bed('string',a,z,HIGH+4.86,.48,4,.26,'pier_capital')
                # Miniature gabled chasses on alternating porphyry and alabaster beds.
                bed('plinth',a,z,HIGH+.86,.78,1.64,.2,'sill')
                bed('casket',a,z,HIGH+1.06,.64,1.48,.74,'vault_rib' if s>0 else 'vault_boss')
                for dz in (-.7,0,.7):
                    bed('strap',a,z+dz,HIGH+1.06,.72,.09,.74,'pier_capital')
                c.plate('pier_capital',[(-.45,0),(.45,0),(0,.54)],1.65,a,HIGH+1.8,z)
            for z in range(46,67,4):
                bed('shaft',a,z,HIGH+.86,.55,.55,4.26)
                c.spire(a,HIGH+5.12,z,.94,4,'pinnacle')
        # Three parallel double-height vessels; intermediate arcades remain open.
        bed(('crypt',x),x,74,-11,12,16,11.45,'floor')
        barrel(c,x,66-WEST,16,7,6,8,flat=True)
        bed(('hall',x),x,74,15,12,16,.75,'floor')
        barrel(c,x,66-WEST,16,29,6,8)
        for z in (66,82):
            c.window('nave_arcade',x,.45,z,12,6.55,.8,glazed=z==82 or x!=0)
            for offset in (-4,0,4):
                c.window("clerestory_frame",x+offset,7,z,4,8,.64,lights=3)
            c.window('nave_arcade',x,HIGH,z,12,13.25,.8,glazed=z==82,lights=4)
            c.rose_wall(x,29,z,12,9.6)
            # Portcullis leaves flank a two-metre guard passage.
            for s in (-1,1):
                for j in range(10):
                    bed('bar',x+s*(1.2+j*.32),z+(.52 if z==66 else -.52),.45,.11,.14,3.8,'ridge')
                for h in (.65,2,4):
                    bed('lock',x+2.65*s,z+(.52 if z==66 else -.52),h,3.16,.22,.16,'pier_capital')
        for s in (-1,1):
            for z in (68,76,80):
                a = x+s*3.7
                bed('safe',a,z,.45,1.6,2.4,1.2,'ridge')
                for i in range(4):
                    bed('ingot',a,z+(i-1.5)*.54,1.65,1.48,.48,.36,'vault_rib')
                bed('press',a,z,HIGH,1.45,2.7,2.8,'ridge')
                for h in range(4):
                    bed('drawer',a-s*.75,z,HIGH+.15+.66*h,.16,2.55,.54,'pier_capital')
    for a in (-18,-6,6,18):
        for z in range(66,83,4):
            bed('buttress',a,z,.45,1.52,1.32,29)
            c.spire(a,29.45,z,1.9,9,'pinnacle')
            if z<82:
                for y,h in ((.45,6.55),(HIGH,13.25)):
                    c.window('clerestory_frame',a,y,z+2,4,h,.78,pi/2,glazed=abs(a)==18)


def route():
    for z in np.arange(33,81,.25):
        yield 0,z,.45
    for z in np.arange(24.75,36,.25):
        yield 0,z,HIGH
    for x in AXES:
        for z in np.arange(36 if x else 44,81,.25):
            yield x,z,HIGH
    for z,y in ((36,HIGH),(44,HIGH),(72,HIGH),(72,.45)):
        for x in np.arange(-12,12.1,.25):
            yield x,z,y


def faults(tri):
    yield from blocked(tri[tri[:,:,2].max(1)>24]+[0,11,0],
                       ((x,z,y+11) for x,z,y in route()))
