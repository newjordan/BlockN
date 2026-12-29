"""Le Grand Pardon — processional descents around the seven shrines."""
from math import pi, cos, sin, tan, ceil
import numpy as np
import trimesh
from .loge import Z, approach
from .stone_routes import blocked

X, F, N = 51, 3.45, 72


def point(a,r,y):
    return np.array([X+r*cos(a),y,Z+r*sin(a)])


def level(i):
    return F+10*min(1,max(0,(N-4-i)/(N-8)))


def extend(c):
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,Z+t),(w,h,d),pardon=tag)

    approach(c,bed,2)
    # Ruled bed joints: both edges drop together, the inner edge more steeply.
    faces = [(0,1,2),(0,2,3),(4,6,5),(4,7,6)]
    for i in range(4):
        j = (i+1)%4
        faces.extend([(i,j+4,j),(i,i+4,j+4)])

    def wedge(a,b,r,w,y,u,h,tag,role='floor'):
        pts = [point(t,d,v) for v0,v1 in ((y,u),(max(0,y-h),max(0,u-h*u/y) if tag=="retaining" else u-h))
               for t,d,v in ((a,r,v0),(a,r+w,v0),(b,r+w,v1),(b,r,v1))]
        m = trimesh.Trimesh(pts,faces,process=False)
        if m.volume<0:
            m.invert()
        c.mesh(role,m,construction='ashlar stack',unit='profile_course',pardon=tag)

    for s in (-1,1):
        for i in range(N):
            a,b = (pi+s*k*pi/N for k in (i,i+1))
            y,u = level(i),level(i+1)
            for j in range(5):
                r = 19+.8*j
                wedge(a,b,r,.8,y,u,.53,('grade',s,i,j))
                if j%2:
                    continue
                # Three continuous retaining walls beneath the ramp.
                count = ceil((y-.53)/.62)
                for k in range(count):
                    v = (y-.53)*(1-k/count)
                    q = (u-.53)*(1-k/count)
                    wedge(a,b,r,.8,v,q,(y-.53)/count,'retaining','transept')
                if j==4 and i>=4 or j==0 and i<N-4:
                    for k in range(2):
                        wedge(a,b,r+.18,.44,y+.55*(k+1),u+.55*(k+1),.55,'coping',
                              'pier_capital' if k else 'transept')
    # Circular choir pavement; shallow foundation continues below the chapels.
    bed('heart',X,0,0,2,2,F,'floor')
    for t in range(-18,19):
        bed("fill",X,t,0,2*(19**2-(abs(t)+.5)**2)**.5,1,F-.65)
    for j in range(18):
        n = 144
        for k in range(n):
            wedge(2*pi*k/n,2*pi*(k+1)/n,j+1,1,F,F,.65,('choir',j))

    def drum(a,r,y,w,h,role='transept'):
        x,_,z = point(a,r,y)
        c.stack_member(role,x,y,z,w,w,h,'CYLINDER')

    def opening(a,r,y,w,h,glass=False):
        x,_,z = point(a,r,y)
        c.window('clerestory_frame' if glass else 'nave_arcade',x,y,z,w,h,.56,
                 pi/2-a,glazed=glass,lights=3)

    for k in range(8):
        a = k*pi/4
        b = a-pi/8
        radius = 8/cos(pi/8)
        drum(b,radius,F,1.25,17)
        for y in (F,F+7.5,F+16.5):
            drum(b,radius,y,1.67,.5,'pier_capital')
        opening(a,8,F,16*tan(pi/8),8)
        opening(a,8,F+8,16*tan(pi/8),9,True)
        x,y,z = point(b,radius,F+17)
        c.spire(x,y,z,1.6,7,'pinnacle')
        # Eight tapering ladders of paired lancets tied by horizontal hoops.
        def node(j,t):
            r = radius*(1-.092*j)
            return (1-t)*point(b,r,y+2*j)+t*point(b+pi/4,r,y+2*j)
        for j in range(10):
            c.rib('pier_capital',[node(j,0),node(j,1)],.19)
            if j<9:
                c.rib('vault_rib',[node(j,0),node(j+1,0)],.29)
                n = 5-j//2
                for l in range(n):
                    c.rib('rose_tracery',[node(j,l/n),node(j+1,(l+.5)/n),node(j,(l+1)/n)],.105)
        c.rib('vault_rib',[node(9,0),point(0,0,42)],.28)
        if not k:
            continue
        # Three glazed walls and crossed ridge ribs for each votive cell.
        opening(a,12,F,6,7)
        opening(a,18,F,6,7,True)
        for s in (-1,1):
            offset = point(a+s*pi/2,3,0)-point(0,0,0)
            x,_,z = point(a,15,F)+offset
            c.window('clerestory_frame',x,F,z,6,7,.48,-a,lights=3)
            c.rib('vault_rib',[point(a,12,F+7)+offset,point(a,15,F+10),point(a,18,F+7)-offset],.24)
            c.tiles('transept_roof',[(0,3),(3*s,0),(3*s,.35),(0,3.35)],6,
                    X+15*cos(a),F+7,Z+15*sin(a),pi/2-a)
        drum(a,16.6,F,1.6,1.1,'pier_capital')
        drum(a,16.6,F+1.1,.48,1.8,'vault_boss')
    c.spire(X,41.8,Z,1.5,6,'pinnacle')
    bed('altar',X,0,F,4,4,1,'pier_capital')
    for k in range(8):
        a = k*pi/4
        drum(a,1.65,F+1,.28,3,'ridge')
        c.rib('pier_capital',[point(a,1.65,F+4),point(a,0,F+7)],.18)
    drum(0,0,F+1,1.8,1.6,'vault_boss')


def route():
    for x in np.arange(8.5,30,.25):
        yield x,0,F+10
    for s in (-1,1):
        for i in range(N):
            for j in (1,2,3):
                a,b = (pi+s*k*pi/N for k in (i,i+1))
                x,y,z = (point(a,19+.8*j,level(i))+point(b,19.8+.8*j,level(i+1)))/2
                yield x,z-Z,y
    for r in np.arange(4,21,.25):
        yield X+r,0,F
    for a in np.arange(160)*pi/80:
        yield X+5*cos(a),5*sin(a),F
    for k in range(1,8):
        for r in np.arange(5,15.6,.25):
            yield X+r*cos(k*pi/4),r*sin(k*pi/4),F


def faults(tri):
    yield from blocked(tri[tri[:,:,0].max(1)>8]-[0,0,Z],route())
