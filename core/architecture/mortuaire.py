"""Mortuaire — descending funeral way and a wheel of burial chambers."""
from math import pi, sin, cos
import numpy as np
from core.architectural_geometry import extrude_profile
from .cathedral import pointed_arc
from .historic import sector_mesh
from .stone_routes import blocked

Z = 86
BAY = pi/6


def polar(a,r):
    return r*sin(a), Z+r*cos(a)


def extend(c,threshold,throat):
    base = c.b-6

    def bed(tag,x,z,y,w,d,h,role='transept'):
        c.ashlar(role,(x,base+y+h/2,z),(w,h,d),mortuaire=tag)

    bed('link',0,33.5,5.55,4,1,.45,'floor')
    bed('cap',0,(34+threshold)/2,12,2*throat,34-threshold,.4,'aisle_roof')
    for s in (-1,1):
        bed('return',s*(throat-.2),(34+threshold)/2,6,.4,34-threshold,6)
    # Three equal drops. Spring lines climb with the road, foundations do not.
    outer,inner = (pointed_arc(4-r,4-r,16) for r in (0,.48))
    for j in range(3):
        y,z = 6-2*j,38+12*j
        bed(('road',j),0,z,y-.5,4.8,8,.5,'floor')
        for x in (-1.8,-.6,.6,1.8):
            for i in range(31):
                a,b = i+int(i>15),i+2+int(i>=15)
                m = extrude_profile(np.vstack((outer[a:b],inner[a:b][::-1])),1.2)
                m.apply_transform([[0,0,1,x],[0,1,0,base+y-4.5],[-1,0,0,z],[0,0,0,1]])
                c.mesh('vault_rib',m,crossing=(j,x,i))
        for s in (-1,1):
            c.plate('wall_spandrel',np.vstack((outer[:17]*[s,1],[-4*s,4])),4.8,
                    0,base+y-4.5,z,pi/2)
            bed('abutment',0,z+s*3.75,-4,5,.5,y-.5)
            x = s*2.18
            for i in range(8):
                c.arch('rose_tracery',x,base+y,z-3.5+i,1,1,.32,.16,pi/2,cusped=True)
            bed('rail',x,z,y+1,.42,8,.24,'pier_capital')
            bed('fin',s*2.65,z+4,-4,1,1.25,y+6)
            c.spire(s*2.65,base+y+2,z+4,1.35,5,'pinnacle')
        for i in range(10):
            h,t = y-.2*(i+1),z+4.2+.4*i
            bed(('step',j,i),0,t,-4,4.8,.4,h+4,'floor')
            for s in (-1,1):
                bed('guard',s*2.2,t,h,.4,.4,1.12)

    def point(a,r,h):
        x,z = polar(a,r)
        return x,base+h,z

    def ring(tag,r,R,y,h,n,role='pier_capital',dr=0,phase=0):
        for k in range(n):
            a = (k+phase)*2*pi/n
            m = sector_mesh(0,Z,r,R,a,a+2*pi/n,base+y,base+y+h,r+dr,R+dr)
            c.mesh(role,m,stone_ring=(tag,k))

    for j in range(5):
        for r in (5,10,15):
            ring(("foundation",r,j),r-1,r,-4+.71*j,.71,8*r,"transept",phase=.5*(j%2))
    c.stack_member("transept",0,base-4,Z,2,2,3.55,"CYLINDER")
    bed('heart',0,Z,-.45,2,2,.45,'floor')
    for r in range(1,16):
        ring(('pave',r),r,r+1,-.45,.45,8*(r+1),'floor',phase=.5*(r%2))
    # The gallery roof steps down from the lantern to the buttress heads.
    for i in range(16):
        ring(('mantle',i),15.35-.6*i,16.3-.6*i,8+.44*i,.44,96,'aisle_roof',-.6,i%2*.5)
    for i in range(12):
        a = i*BAY
        p = a+BAY/2
        for r,y,h,open_bay in [(16,0,8,i==6),(6,0,10,True),(6,10,5.04,False),(6,15.04,10,True)]:
            x,z = polar(a,r*cos(BAY/2))
            c.window('nave_arcade' if open_bay else 'aisle_window',x,base+y,z,
                     2*r*sin(BAY/2),h,.64,a,glazed=not open_bay)
        for r,H,w in [(6,25.04,.94),(16,9,1.28)]:
            x,z = polar(p,r)
            c.stack_member('transept',x,base,z,w,w,H,'CYLINDER')
            c.spire(x,base+H,z,w*1.4,5,'pinnacle')
        c.rib('vault_rib',[point(p,r,h) for r,h in [(16,7.8),(13,10),(9,12.9),(6,15)]],.27)
        # Two-sided loculi, each tablet closed with a contrasting inset seal.
        for k in range(4):
            r = 10.25+1.25*k
            x,z = polar(p,r)
            for j in range(6):
                y = base+.76*j
                c.plate('transept',[(-.78,0),(.78,0),(.78,.76),(-.78,.76)],1.25,x,y,z,p)
                for s in (-1,1):
                    u,v = x+s*.8*cos(p),z-s*.8*sin(p)
                    c.plate('pier_capital',[(-.47,0),(.47,0),(.47,.56),(-.47,.56)],.11,u,y+.1,v,p+pi/2)
                    c.plate('ridge',[(0,0),(.18,.2),(0,.4),(-.18,.2)],.12,
                            u+s*.06*cos(p),y+.18,v-s*.06*sin(p),p+pi/2,seal=(i,k,j,s))
        # Counter-wound open stone cage tying the two lantern cornices.
        for s in (-1,1):
            c.rib('rose_tracery',[point(p+s*BAY*t,6.47,15.04+10*t) for t in np.linspace(0,1,17)],.13)
    for i,y in enumerate((15.04,25.04)):
        ring(('belt',i),5.48,6.65,y,.52,48)
    for i in range(24):
        ring(('needle',i),5.7-i*.23,6.33-i*.23,25.56+.65*i,.65,36,'transept_roof',-.23,i%2*.5)
    c.spire(0,base+41.16,Z,1.64,5,'pinnacle')
    ring('altar',.72,1.55,0,.65,16)
    bed('mensa',0,Z,.65,3,2,.36,'pier_capital')


def route():
    for z in np.arange(33,34,.25):
        yield 0,z,6
    for j in range(3):
        for z in np.arange(34,42,.25):
            yield 0,z+12*j,6-2*j
        for i in range(10):
            yield 0,42.2+12*j+.4*i,6-2*j-.2*(i+1)
    for a in np.linspace(0,2*pi,204,endpoint=False):
        yield *polar(a,8),0
    for i in range(12):
        for r in np.arange(2,15.26,.25):
            yield *polar(i*BAY,r),0


def faults(tri):
    yield from blocked(tri[tri[:,:,2].max(1)>32]-[0,-5.55,0],route())
