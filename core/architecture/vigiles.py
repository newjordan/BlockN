"""Les Vigiles: separated high and low processions meet under a crown of light."""
from math import pi, sin, cos, tan
import numpy as np
from .galilee import barrel, WEST
from .historic import sector_mesh
from .stone_routes import blocked

Z, BAY, LOW = 98, pi/8, -5.55


def point(a,r,y):
    return r*sin(a),y,Z+r*cos(a)


def extend(c,threshold,throat):
    def bed(tag,x,z,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,z),(w,h,d),vigiles=tag)

    bed('link',0,33.5,0,4,1,.45,'floor')
    bed('cap',0,(34+threshold)/2,6.45,2*throat,34-threshold,.4,'aisle_roof')
    for s in (-1,1):
        bed('return',s*(throat-.2),(34+threshold)/2,.45,.4,34-threshold,6)
    bed('landing',0,36,-11,26,4,11.45,'floor')
    bed('garth',0,50,-11,26,24,5.45,'floor')
    # Two flights of mourners flank the raised singers' walk. Each bay
    # drops a metre but the forward jamb continues down to the next bed.
    for s in (-1,1):
        x = 10*s
        for j in range(6):
            z,y = 38+3*j,.45-j
            for k in range(5 if j<5 else 4):
                bed(('tread',s,j,k),x,z+.3+.6*k,LOW,5,.6,y-LOW-.2*(k+1),'floor')
            for u in (-2.3,2.3):
                c.window('nave_arcade',x+u,y,z+1.5,3,5,.42,pi/2,glazed=False)
                bed('heel',x+u,z+2.84,y-1,.45,.32,1)
                bed('crest',x+u,z,y+5,.65,.65,.5,'pier_capital')
                c.spire(x+u,y+5.5,z,.86,2.6,'pinnacle')
            bed('hood',x,z+1.5,y+5,5.3,3,.4,'aisle_roof')
        for j in range(5):
            z = 40+4*j
            c.window('nave_arcade',2.75*s,LOW,z,4,2.55,.6,pi/2,glazed=False)
            c.arch('rose_tracery',2.75*s,.45,z,4,1.18,.36,.16,pi/2,cusped=True)
            bed('handrail',2.75*s,z,1.63,.44,4,.22,'pier_capital')
    barrel(c,0,38-WEST,20,-3,3,3,flat=True)
    bed('walk',0,48,0,6,20,.45,'floor')
    bed('overpass',0,60,0,8,4,.45,'floor')
    for s in (-1,1):
        c.window('nave_arcade',s*3.7,LOW,60,4,5.55,.6,pi/2,glazed=False)
    # Two superimposed galleries: six transverse bays of sealed chests per side.
    bed('raft',0,74,-11,10,24,5.45,'floor')
    barrel(c,0,62-WEST,24,-3,4,3,flat=True)
    bed('upper',0,74,0,10,24,.45,'floor')
    barrel(c,0,62-WEST,24,6,4,4,flat=True)
    bed('lead',0,74,10,10,24,.38,'aisle_roof')
    for s in (-1,1):
        for j in range(7):
            z = 62+4*j
            bed('buttress',4.49*s,z,LOW,1.4,1,16.55)
            c.spire(4.49*s,11,z,1.56,5,'pinnacle')
            if j==6:
                break
            for level,y,h in [(0,LOW,2.55),(1,.45,5.55)]:
                c.window('nave_arcade',4*s,y,z+2,4,h,.6,pi/2,glazed=False)
                for k in range(3+level):
                    b = y+k*.59
                    bed('coffer',3.15*s,z+2,b,1.13,2.66,.48)
                    bed(('lid',s,j,level,k),3.15*s,z+2,b+.48,1.24,2.76,.11,'pier_capital')
                    for t in (-1,1):
                        bed('seal',2.55*s,z+2+.76*t,b+.1,.1,.3,.3,'ridge')
    bed("balcony",0,85.8,.45,5,.36,1,"pier_capital")
    # Sixteen radial tombs on the axes of the buttresses; open spokes between.
    def ring(tag,r,R,y,h,role='pier_capital',dr=0):
        for k in range(64):
            m = sector_mesh(0,Z,r,R,k*BAY/4,(k+1)*BAY/4,y,y+h,r+dr,R+dr)
            c.mesh(role,m,vigiles=(tag,k))

    for j in range(7):
        for r in (4,8,12):
            ring(('foot',j,r),r-.9,r+.4,-11+j*5/7,5/7,'transept')
    c.stack_member('transept',0,-11,Z,2,2,5.45,'CYLINDER')
    for r in range(1,12):
        ring(('floor',r),r,r+1,-6,.45,'floor')
    ring('edge',12,12.42,-6,.45,'floor')
    ring('altar',.64,1.65,LOW,.85)
    bed('table',0,Z,LOW+.85,2.8,2,.26,'pier_capital')
    for j in range(14):
        ring(('shell',j),11.46-.5*j,12.48-.5*j,6+.4*j,.4,'aisle_roof',-.5)
    for i in range(16):
        a = i*BAY
        p = a+BAY/2
        for r,y,h in [(12,LOW,5.55),(12,0,6),(5,LOW,18.35),(5,12.8,8)]:
            x,_,z = point(a,r,0)
            c.window('nave_arcade',x,y,z,2*r*tan(BAY/2),h,.6,a,glazed=False)
        for r,h in [(12,6),(5,20.8)]:
            x,_,z = point(p,r/cos(BAY/2),0)
            c.stack_member('pier_shaft',x,LOW,z,.92,.92,h-LOW,'CYLINDER')
            c.spire(x,h,z,1.25,4,'pinnacle')
        c.rib('vault_rib',[point(p,12-7*t,5.6+6.8*t) for t in np.linspace(0,1,12)],.24)
        for j,(w,d,h,role) in enumerate([(1.82,3.5,.32,'sill'),(1.45,3.2,.82,'transept'),
                                          (1.65,3.4,.22,'pier_capital')]):
            x,y,z = point(p,8.72,LOW+(0,.32,1.14)[j])
            c.plate(role,[(-w/2,0),(w/2,0),(w/2,h),(-w/2,h)],d,x,y,z,p,tomb=(i,j))
    # A shrinking lattice: every diagonal terminates at the next belt joint.
    for j in range(9):
        y,r = 20.8+2.4*j,5-.55*j
        ring(('belt',j),r-.32,r+.32,y,.32)
        if j<8:
            for i in range(16):
                for s in (-1,1):
                    c.rib('rose_tracery',[point(i*BAY,r,y+.16),
                          point((i+s)*BAY,r-.55,y+2.56)],.14,lattice=(j,i,s))
    c.spire(0,40.32,Z,1.65,6,'pinnacle')


def route():
    for z in np.arange(33,85.6,.25):
        yield 0,z,.45
    for x in np.arange(-10,10.1,.25):
        yield x,36,.45
        yield x,60,LOW
    for s in (-1,1):
        for z in np.arange(36,38,.25):
            yield 10*s,z,.45
        for i in range(30):
            yield 10*s,38.3+i*.6,.45-.2*(i+1)
        for z in np.arange(56,60,.25):
            yield 10*s,z,LOW
    for z in np.arange(60,92,.25):
        yield 0,z,LOW
    for a in np.linspace(0,2*pi,192,endpoint=False):
        x,y,z = point(a,6,LOW)
        yield x,z,y
    for i in range(16):
        for r in np.arange(2,11.76,.25):
            x,y,z = point(i*BAY,r,LOW)
            yield x,z,y


def faults(tri):
    yield from blocked(tri[tri[:,:,2].max(1)>32]+[0,11,0],
                       ((x,z,y+11) for x,z,y in route()))
