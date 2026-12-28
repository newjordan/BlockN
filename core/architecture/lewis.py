"""Lewis — the stone setters' stair, flyer walk and ridge treadwheel."""
from math import pi, cos, sin
import numpy as np
from .historic import sector_mesh
from .masons_lodge import DECK
from .stone_routes import blocked

X, Z = -20, -10
TURN = pi/16
TOP = DECK+48*.19


def works(c):
    def lay(tag,x,y,z,w,h,d,role='transept'):
        c.ashlar(role,(x,y+h/2,z),(w,h,d),lewis=tag)

    lay('bed',-19.5,0,Z,11,.45,7,'foundation')
    c.stack_member('pier_shaft',X,.45,Z,1.7,1.7,21,'CYLINDER',lewis='newel')
    # The first and last treads face opposite bridges. Stacked
    # tiers of open tracery leave the newel visible through the shaft.
    for i in range(49):
        a = pi+i*TURN
        y = DECK+.19*i
        c.mesh('approach_step',sector_mesh(X,Z,.82,2.34,a-TURN/2,a+TURN/2,y-.37,y),lewis=('rise',i))
    for i in range(12):
        a = (i+.5)*pi/6
        x,z = X+2.49*cos(a),Z+2.49*sin(a)
        lay('shaft',x,.45,z,.39,19.2,.39,'tower_shaft')
        c.spire(x,19.65,z,.56,3.4,'pinnacle')
        for j in range(6):
            if (i,j) in ((6,2),(0,4),(0,5)):
                continue
            b = i*pi/6
            c.window('nave_arcade',X+2.35*cos(b),.45+j*3.2,Z+2.35*sin(b),1.26,3.2,.22,pi/2-b,glazed=False)
        for j in range(3):
            c.mesh('aisle_roof',sector_mesh(X,Z,.8+j*.64,1.44+j*.64,a,a+pi/6,19.65,20),lewis=('cap',j,i))
    c.spire(X,20,Z,2.5,9,'pinnacle')
    for side,y,end in [(-1,DECK,-25),(1,TOP,-14.6)]:
        start = X+side*2.31
        mid,length = (start+end)/2,abs(start-end)
        lay(('span',side),mid,y-.44,Z,length,.44,1.45,'floor')
        for s in (-1,1):
            lay('rail',mid,y,Z+s*.68,length,.87,.14,'sill')
        c.window('nave_arcade',mid,.45,Z,length,y-.89,1.1,glazed=False)
    # Three storeys of relieving arches support the narrow setting-out walk.
    lay('toe',-13.85,0,-11,1.5,.45,12,'foundation')
    for j in range(4):
        z = -15.5+3*j
        for k in range(3):
            c.window('nave_arcade',-13.85,.45+k*5.05,z,3,5.05,1.25,pi/2,glazed=False)
        lay(('walk',j),-13.85,15.6,z,1.5,.45,3,'floor')
        if j!=2:
            lay('rail',-14.53,TOP,z,.14,.9,3,'sill')
    # Treadwheel on a triangulated saddle straddling the ridge. The fall
    # clears the west gable and terminates in a two-leg lifting bridle.
    def rod(tag,p,q,r=.12):
        c.rib('rose_tracery',[p,q],r,lewis=tag)
    for s in (-1,1):
        x = -32+s*1.25
        for k in (-1,1):
            rod('trestle',(x,23.22,-29+2*k),(x,27.6,-29),.22)
        for r in (2,2.32):
            c.rib('window_tracery',[(x,27.6+r*cos(i*pi/24),-29+r*sin(i*pi/24)) for i in range(48)],.12,closed=True,lewis='rim')
        for i in range(12):
            a = i*pi/6
            rod('spoke',(x,27.6,-29),(x,27.6+2*cos(a),-29+2*sin(a)))
    for i in range(32):
        a = i*pi/16
        y,z = 27.6+2.17*cos(a),-29+2.17*sin(a)
        rod(('rung',i),(-33.25,y,z),(-30.75,y,z),.14)
    rod('axle',(-34,27.6,-29),(-30,27.6,-29),.28)
    rod('mast',(-32,24.6,-25),(-32,34,-25),.36)
    rod('jib',(-32,31,-25),(-32,33,-38),.29)
    for z in (-19,-38):
        rod('stay',(-32,34,-25),(-32,24.8 if z==-19 else 33,z))
    rod('haul',(-32,27.6,-29),(-32,33,-38),.08)
    rod('fall',(-32,33,-38),(-32,12,-38),.09)
    for s in (-1,1):
        rod('bridle',(-32,12,-38),(-32+s*.8,10.9,-38),.08)
    lay('load',-32,10,-38,2,.9,1.2,'pier_capital')


def route():
    for x in np.arange(-36.5,-22.34,.17):
        yield x,Z,DECK
    for i in range(49):
        a = pi+i*TURN
        for r in (1.27,1.8,2.17):
            yield X+r*cos(a),Z+r*sin(a),DECK+.19*i
    for x in np.arange(-17.68,-13.8,.15):
        yield x,Z,TOP
    for z in np.arange(-16.8,-5.05,.17):
        yield -13.85,z,TOP


def faults(tri):
    yield from blocked(tri[tri[:,:,0].min(1)<-13],route())
