"""Chasuble — a vesting court and five-sided apse beneath a chained library."""
from math import pi, sin, cos
import numpy as np
from .cathedral import pointed_arc
from .historic import hull, sector_mesh
from .ribvault import web_courses

X = 20
TURN = pi/8


def sacristy(c):
    z = c.cross
    def lay(part,u,v,y,w,d,h,role='transept'):
        c.ashlar(role,(X+u,c.b+y+h/2,z+v),(w,h,d),chasuble=part)

    edge = c.w*.51-X
    lay('court',(edge+30.6)/2,0,-c.b,30.6-edge,13,c.b,'foundation')
    lay('stairbed',15,-9.25,-c.b,7,5.5,c.b,'foundation')
    spring = c.b+11
    arc = pointed_arc(5,5,16)
    for u in range(0,31,10):
        c.rib('vault_rib',[(X+u,spring+b,z+a) for a,b in arc],.24)
        if u in (0,30):
            for half in (arc[:17],arc[16:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,X+u,spring,z,pi/2)
            c.window('clerestory_frame',X+u,c.b+6,z,10,5,.6,pi/2,lights=4)
            if not u:
                for v,w in ((-3.5,3),(0,4),(3.5,3)):
                    c.window('west_portal',X,c.b,z+v,w,6,.6,pi/2,glazed=False)
        for s in (-1,1):
            for j in range(4):
                depth = 1.6-.35*j
                lay('spur',u,s*(5.6+depth/2),2.75*j,1,depth,2.75,'porch_spur')
            c.profiled_prism('pinnacle',X+u,spring,z+s*5.4,.55,.55,4.8)
            if u==30:
                continue
            for half in (arc[:17],arc[16:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,X+u+5,spring,z+s*5.3)
            c.rib('vault_rib',[(X+u+5+a,spring+b,z+s*5) for a,b in arc],.2)
            c.rib('vault_rib',[(X+u+5+a,spring+b,z+s*a) for a,b in arc],.22)
            if s<0 and u==10:
                for y in (0,6):
                    c.window('nave_arcade',X+15,c.b+y,z-5.3,3,4,.6,glazed=False)
                    lay('head',15,-5.3,y+4,3,.6,1.7 if not y else 1)
                for x in (11.75,18.25):
                    lay('shoulder',x,-5.3,0,3.5,.6,11)
            else:
                for x in (u+2.5,u+7.5):
                    for y,h in ((0,6),(6,5)):
                        lay('sill',x,s*5.3,y,5,.6,1.45)
                        c.window('clerestory_frame',X+x,c.b+y+1.45,z+s*5.3,5,h-1.45,.6)
        if u<30:
            profile = [(1+a/5,spring+b) for a,b in arc[:17]]
            for k,m in web_courses(profile,5,z-5,z+5,.22):
                m.apply_translation((X+u+5,0,0))
                c.mesh('vault_web',m,construction='ashlar stack',unit='web',course=k,chasuble=('bay',u))
            lay('boss',u+5,0,15.4,.86,.86,.7,'vault_boss')

    # Stone diaphragm arches carry the reading floor; leave the first bay open.
    for station in (10.4,12,13.6,16.4,18.6,20.8,23,25.2,27.4,29.6):
        c.window('nave_arcade',X+station,c.b,z,10,5.55,.8,pi/2,glazed=False)
    lay('library',20,0,5.55,20,10,.45,'floor')
    lay('rail',10.14,0,6,.28,10,1,'sill')
    for s in (-1,1):
        for j in range(8):
            u = 11.5+2.4*j
            if s<0 and j in (1,2):
                continue
            lay('chest',u,4*s,0,1.8,1,.82,'cloister_pier')
            lay('lid',u,4*s,.82,1.94,1.12,.13,'pier_capital')
            for x in (u-.78,u+.78):
                lay('leg',x,s*2.6,6,.2,1.3,.94)
            lay('desk',u,s*2.6,6.94,2,1.5,.12,'pier_capital')
            for i in range(3):
                lay('folio',u+.58*(i-1),s*2.5,7.06,.51,.74,.1,'vault_boss')

    def carve(part,m,role,k):
        c.mesh(role,m,construction='ashlar stack',unit='wedge',course=k,chasuble=part)

    # Radial chapel: the five lancets follow chord normals. Fan beds converge
    # on the midpoint of the library's end sill, below its great window.
    for i in range(5):
        a = (i-2)*pi/5
        r = 5.3*cos(pi/10)
        w = 10.6*sin(pi/10)
        for y,h,role in ((0,1.3,'transept'),(5,.24,'sill')):
            c.plate(role,[(-w/2,0),(w/2,0),(w/2,h),(-w/2,h)],.6,
                    X+30+r*cos(a),c.b+y,z+r*sin(a),pi/2-a)
        c.window('clerestory_frame',X+30+r*cos(a),c.b+1.3,z+r*sin(a),w,3.7,.6,pi/2-a)
        for k in range(10):
            for roof in (False,True):
                for l in range(4):
                    points = []
                    for f in (l/4,(l+1)/4):
                        for j in (k,k+1):
                            dx,dz = .56*j*cos(pi/10),.56*j*sin(pi/10)*(2*f-1)
                            for dy in (0,.28 if roof else c.b):
                                points.append((X+30+dx*cos(a)-dz*sin(a),c.b+(6-.1*j if roof else 0)-dy,
                                               z+dx*sin(a)+dz*cos(a)))
                    carve(('fan' if roof else 'apse',i),hull(points),'vault_web' if roof else 'foundation',k)
        t = a-pi/10
        c.rib('vault_rib',[(X+30+.56*j*cos(t),c.b+5.7-.1*j,z+.56*j*sin(t)) for j in range(10)],.15)
    lay('altar',33,0,0,1.2,2.6,1,'pier_capital')

    # Two complete turns, each cantilevering from a continuous stone newel.
    c.stack_member('cloister_pier',X+15,c.b,z-8.6,1,1,11,'CYLINDER')
    for j in range(1,33):
        a = pi/2+j*TURN
        top = c.b+6*j/32
        for r,R in ((.48,1.4),(1.4,2.2),(2.2,2.9)):
            m = sector_mesh(X+15,z-8.6,r,R,a-TURN/2,a+TURN/2,top-.28,top)
            carve(('rise',j),m,'approach_step',j)
        if j%16:
            carve('guard',sector_mesh(X+15,z-8.6,2.73,2.9,a-TURN/2,a+TURN/2,top,top+.78),'sill',j)
    lay('bridge',15,-5.3,5.7,3,.6,.3,'floor')
    lay('tongue',15,-5.7,5.7,1,.2,.3,'floor')
    for x in (11.7,18.3):
        lay('tower',x,-8.6,0,.6,6,11)
    for y in (0,5.5):
        lay('tower',15,-11.7,y,7,.6,1.5)
        c.window('clerestory_frame',X+15,c.b+y+1.5,z-11.7,7,4,.6,lights=3)
    lay('cap',15,-8.6,11,7,7,.45,'floor')
    for i in range(14):
        width = 7-.48*i
        lay('spire',15,-8.6,11.45+.5*i,width,width,.5,'pinnacle')


def route():
    for x in np.arange(-4,32.1,.25):
        yield x,0,0
        if 11<=x<=29:
            yield x,0,6
    for y in (0,6):
        for v in np.arange(-6.75,.01,.25):
            yield 15,v,y
    for j in range(1,33):
        a = pi/2+j*TURN
        yield 15+1.85*cos(a),-8.6+1.85*sin(a),6*j/32


def faults(tri,cross):
    """Vertical rays through real triangle beds (sector AABBs overlap)."""
    tri = tri[tri[:,:,0].max(1)>X-4.1]-[X,.45,cross]
    from .stone_routes import blocked
    yield from blocked(tri,route())
