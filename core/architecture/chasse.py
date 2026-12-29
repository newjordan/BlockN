"""La Châsse — two processional turns inside the treasury drum."""
from math import pi, sin, cos
import numpy as np
from .historic import sector_mesh
from .stone_routes import blocked

Z = 70
STEP = pi/32
BAY = 4*STEP


def polar(a,r):
    return r*sin(a), Z+r*cos(a)


def level(i):
    return .15*min(120,max(0,123-i))


def extend(c,threshold,throat):
    base = c.b-18

    def bed(tag,x,z,y,w,d,h,role='transept'):
        c.ashlar(role,(x,base+y+h/2,z),(w,h,d),chasse=tag)

    def wedge(tag,a,b,r,R,y,h,role='transept',dr=0):
        m = sector_mesh(0,Z,r,R,pi/2-b,pi/2-a,base+y,base+y+h,r+dr,R+dr)
        c.mesh(role,m,chasse=tag)

    def belt(tag,n,r,R,y,h,role='transept',dr=0,phase=0):
        for k in range(n):
            a = (k+phase)*2*pi/n
            wedge((tag,k),a,a+2*pi/n,r,R,y,h,role,dr)

    bed('link',0,33.5,17.55,4,1,.45,'floor')
    bed('cap',0,(34+threshold)/2,24,2*throat,34-threshold,.4,'aisle_roof')
    for s in (-1,1):
        bed('return',s*(throat-.2),(34+threshold)/2,18,.4,34-threshold,6)
    # Five bays of pierced choir screen; the last span bears on the helical landing.
    for j in range(5):
        z = 36.5+5*j
        bed(('deck',j),0,z,17.4,4,5,.6,'floor')
        for s in (-1,1):
            x = 1.85*s
            for k in range(5):
                c.arch('rose_tracery',x,c.b,z-2+k,1,3.6,.3,.15,pi/2,cusped=True)
            bed('frieze',x,z,21.6,.52,5,.44,'pier_capital')
            c.plate('aisle_roof',[(0,1.8),(2.24*s,0),(2.24*s,.36),(0,2.16)],5,0,c.b+4,z)
        if j<4:
            bed('pier',0,z-2.5,-4,4.6,1,17.4+4)
        else:
            bed('pier',0,z-2.5,7,4.6,1,10.4)
        c.arch('vault_rib',0,c.b,z-2.5,4,5.8,.48,.32)
    bed("threshold",0,59.1,17.52,4,.2,.48,"floor")
    # Split the tread into three radial leaves, with a deeper soffit against the core.
    for i in range(128):
        a = pi+(i-2)*STEP
        y = level(i)
        for j,(r,R) in enumerate([(6.4,8),(8,9.5),(9.5,11)]):
            h = 1.5-.42*j
            wedge(('rise',i,j),a,a+STEP,r,R,y-h,h,'floor')
        if 4<=i<124:
            wedge(('rail',i),a,a+STEP,10.64,11,y,.93)
            wedge(('coping',i),a,a+STEP,10.54,11.1,y+.93,.2,'pier_capital')
    # Annular beds, cellar walk and sixteen secure wedge rooms.
    for j in range(6):
        for r in (7,11,15,18,21):
            belt(('foot',j,r),8*r,r-1,r,-4+.6*j,.6,phase=.5*(j%2))
    for r in range(11,21):
        belt(('walk',r),8*r,r,r+1,-.4,.4,'floor',phase=.5*(r%2))
    for r in range(14,21):
        belt(('roof',r),8*r,r,r+1,6.4,.6,'aisle_roof')
    for i in range(16):
        a = i*BAY
        p = a+BAY/2
        for j in range(10):
            y = .64*j
            for k in range(4):
                r = 15+1.5*k
                wedge(('wall',i,j,k),p-.017,p+.017,r,r+1.5,y,.64)
            for k in range(6):
                b = a-BAY/2+k*BAY/6
                wedge(('back',i,j,k),b,b+BAY/6,20.25,21,y,.64)
        x,z = polar(a,14.7)
        c.window('nave_arcade',x,base,z,30*sin(BAY/2),6.4,.7,a,glazed=False)
        for k in range(-8,9):
            if abs(k)>3:
                x,z = polar(a+k*.019,14.7)
                c.stack_member('ridge',x,base,z,.095,.095,4.5,'CYLINDER')
        # Gold-edged stone caskets flanking the inspection aisle.
        for s in (-1,1):
            for k in range(3):
                b = a+s*.119
                r = 16.3+1.3*k
                for j,(w,y,h,role) in enumerate([(.048,0,.8,'transept'),(.056,.8,.18,'ridge'),
                                                  (.042,.98,.62,'pier_capital'),(.05,1.6,.15,'ridge')]):
                    wedge(('chest',i,s,k,j),b-w,b+w,r-.54,r+.54,y,h,role)
                x,z = polar(b,r)
                c.spire(x,base+1.75,z,.8,1,'pinnacle')
        # Five superimposed lancet orders, continuous shafts and a flying stone crown.
        x,z = polar(a,6.5)
        for j in range(5):
            c.window('aisle_window',x,base-.4+8*j,z,13.25*sin(BAY/2),8,.74,a,glazed=j%2==0)
        x,z = polar(p,6.7)
        c.stack_member('transept',x,base-.4,z,.85,.85,41,'CYLINDER')
        c.spire(x,base+40.6,z,1.25,6,'pinnacle')
        x,z = polar(p,20.5)
        c.stack_member('transept',x,base+7,z,1.24,1.24,10,'CYLINDER')
        c.spire(x,base+17,z,1.65,6,'pinnacle')
        for h in (11,16):
            pts = [(r,base+h+12*t**.55) for t in np.linspace(0,1,25) for r in [20.5-13.8*t]]
            c.rib('vault_rib',[(polar(p,r)[0],y,polar(p,r)[1]) for r,y in pts],.34)
    for j in range(5):
        belt(('cord',j),48,5.95,7.16,7.25+8*j,.55,'pier_capital')
    for j in range(32):
        belt(('spire',j),48,6-.18*j,6.85-.18*j,39.8+.69*j,.69,'transept_roof',-.18,j%2*.5)
    c.spire(0,base+61.88,Z,2.25,7,'pinnacle')


def route():
    for z in np.arange(33,59,.25):
        yield 0,z,18
    for i in range(128):
        for r in (7.8,9,10.1):
            yield *polar(pi+(i-1.5)*STEP,r),level(i)
    for r in np.arange(10.25,13,.25):
        yield *polar(pi-3*STEP,r),0
    for a in np.linspace(0,2*pi,320,endpoint=False):
        yield *polar(a,13),0
    for i in range(16):
        for r in np.arange(13,20,.25):
            yield *polar(i*BAY,r),0


def faults(tri):
    yield from blocked(tri[tri[:,:,2].max(1)>32]+[0,17.55,0],route())
