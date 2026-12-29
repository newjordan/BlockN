"""Feretory — two processional ways over a cleft, meeting at the shrine wheel."""
from math import sin, cos, pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .cathedral import pointed_arc
from .historic import hull, sector_mesh
from .ribvault import web_courses
from .stone_routes import blocked

Z = 73


def extend(c, threshold, throat):
    b = c.b
    gold = 'pier_capital'

    def bed(tag,x,z,y,w,d,h,role='transept'):
        c.ashlar(role,(x,b+y+h/2,z),(w,h,d),feretory=tag)

    bed('link',0,33.5,-.45,4,1,.45,'floor')
    bed('narthex',0,37,-5.4,18,6,5.4)
    bed('porch',0,(34+threshold)/2,6,2*throat,34-threshold,.4,'aisle_roof')
    bed('gallery',0,37,6,18,6,.4,'aisle_roof')
    bed('crypt',0,Z,-5.4,18,18,.4,'floor')
    bed('dais',0,Z,-.48,18,18,.48,'floor')
    for s in (-1,1):
        bed('cheek',s*(throat-.2),(34+threshold)/2,0,.4,34-threshold,6)
        bed('back',s*(9+throat)/2,34,0,9-throat,.48,6)
        c.window('aisle_window',s*9,b,37,6,6,.46,pi/2)
        x = s*6
        for j in range(4):
            z = 43+6*j
            bed(('span',s,j),x,z,-.5,4,6,.5,'floor')
            bed('hood',x,z,5,4,6,.4,'aisle_roof')
            for side in (-1,1):
                u = x+side*1.68
                bed('rail',u,z,0,.44,6,.92)
                c.arch('nave_arcade',u,b,z,6,5,.55,.42,pi/2,cusped=True)
                c.window('nave_arcade',u,b-5.4,z,6,4.9,.64,pi/2,glazed=False)
                if j<3:
                    bed('pier',u,z+3,-5.4,1,1,11)
                    c.spire(u,b+5.6,z+3,1,3,'pinnacle')
            # Central load-bearing order, one wedge straddling the apex.
            outer,inner = pointed_arc(3,3.2,12),pointed_arc(2.54,2.74,12)
            for i in range(23):
                a,d = i+int(i>11),i+2+int(i>=11)
                m = extrude_profile(np.vstack((outer[a:d],inner[a:d][::-1])),1.2)
                m.apply_transform([[0,0,1,x],[0,1,0,b-3.7],[-1,0,0,z],[0,0,0,1]])
                c.mesh('vault_rib',m,order=(s,j,i))
            for dz in (-2.76,2.76):
                bed('springer',x,z+dz,-5.4,1.2,.48,1.7)
        # Open returns from the upper west bay to the lower east bay.
        u = s*10.5
        bed('head',u,66,-5.4,3,4,5.4)
        for i in range(25):
            bed(('step',s,i),u,68.16+.32*i,-5.4,3,.32,5.2-.2*i,'floor')
        bed('foot',u,79,-5.4,3,6,.4,'floor')
        bed('revetment',s*12,73,-5.4,.55,18,6.5)
        bed('end',u,82,-5.4,3,.5,6.5)
        bed('guard',u,64,0,3,.5,1.1)
        for t in (-6,0,6):
            for u,v,angle,door,lower in [(t,Z+9*s,0,s<0 and t!=0,False),
                                          (9*s,Z+t,pi/2,t==-6,t==6)]:
                c.window('nave_arcade',u,b-5,v,6,4.52,.6,angle,glazed=False)
                if not lower:
                    bed('bank',u,v,-5,.64 if angle else 6,6 if angle else .64,4.52)
                c.window('nave_arcade' if door else 'aisle_window',u,b,v,6,8,.56,angle,glazed=not door)
                c.window('clerestory_frame',u,b+8,v,6,7,.5,angle,lights=3)
                if angle and t!=-6:
                    bed('sill',u,v,0,.7,6,1)
    c.window('aisle_window',0,b,40,6,6,.52)
    for s in (-1,1):
        c.window('nave_arcade',6*s,b,40,6,6,.52,glazed=False)
    for x in (-9,-3,3,9):
        for z in (64,70,76,82):
            bed('column',x,z,-5,.85,.85,2.35)
            bed('impost',x,z,-2.95,1.2,1.2,.36,gold)
            if abs(x)==9 or abs(z-Z)==9:
                bed('spur',x,z,-2.6,.96,.96,18.1,'buttress_pier')
                c.spire(x,b+15.5,z,1.45,6,'pinnacle')
    arc = pointed_arc(3,2.05,10)
    profile = [(1+p/3,b-2.78+h) for p,h in arc[:11]]
    for z in (67,73,79):
        for x in (-6,0,6):
            for course,m in web_courses(profile,3,z-3,z+3,.25):
                c.mesh('vault_web',m.apply_translation((x,0,0)),construction='ashlar stack',unit='web',course=course)
            for s in (-1,1):
                c.rib('vault_rib',[(x+p,b-2.78+h,z+s*p) for p,h in arc],.18,diagonal=(x,z,s))
            bed('boss',x,z,-1.1,.62,.62,.62,'vault_boss')
            if x:
                bed('vestment chest',x,z+1.9,-5,3,.86,.9)
                bed('lid',x,z+1.9,-4.1,3.2,1,.14,gold)
    # Four planes narrow to a square glazed lantern.
    for side in range(4):
        a = side*pi/2
        for j in range(18):
            for k in range(8):
                roof = hull([(r*(sin(a)+t*cos(a)),b+15+.5*(j+i)+dy,Z+r*(cos(a)-t*sin(a)))
                             for i in (0,1) for r in (9-(j+i)/3,)
                             for t in ((k-4)/4,(k-3)/4) for dy in (0,.28)])
                c.mesh('aisle_roof',roof,pitch=(side,k,j))
        c.window('aisle_window',3*sin(a),b+24,Z+3*cos(a),6,7,.54,a)
    c.spire(0,b+31,Z,6.6,16,'spire')
    wheel(c,0)


def wheel(c,phase):
    """Phase in radians; fixed pintle and race beneath twelve turning aedicules."""
    b = c.b
    c.stack_member('pier_capital',0,b,Z,.84,.84,10,'CYLINDER')
    for i in range(24):
        a = i*pi/12
        for name,r,R,y,h,offset in [('race',3,3.6,0,.52,0),('table',2.65,4,.52,.48,phase),
                                     ('corona',2.75,3.95,5,.35,phase)]:
            m = sector_mesh(0,Z,r,R,a+offset,a+offset+pi/12,b+y,b+y+h)
            c.mesh('pier_capital',m,wheel_ring=(name,i))
    for i in range(12):
        a = phase+i*pi/6
        x,z = 3.35*sin(a),Z+3.35*cos(a)
        c.arch('rose_tracery',x,b+1,z,1.8,4,.32,.2,a,cusped=True)
        c.stack_member('pier_capital',x,b+1,z,.74,.74,.68,'CYLINDER')
        c.add('pier_capital',(x,b+2.03,z),(.54,.7,.54),'CYLINDER',radius=.27,height=.7,relic=i)
        c.placements[-1].material = (155,37,47,255) if i%2 else (28,112,153,255)
        c.spire(x,b+2.38,z,.76,1.1,'pinnacle')
        c.spire(x,b+5.35,z,.88,2.2,'pinnacle')
        c.rib('rose_tracery',[(0,b+9,Z),(x*.65,b+8,z*.65+Z*.35),(x,b+5.35,z)],.14)


def route():
    for z in np.arange(33,37,.25):
        yield 0,z,0
    for s in (-1,1):
        for x in np.arange(0,6,.25):
            yield s*x,37,0
            yield s*x,79,-5
        for z in np.arange(37,74,.25):
            yield s*6,z,0
        for x in np.arange(6,10.51,.25):
            yield s*x,67,0
            yield s*x,79,-5
        for i in range(25):
            yield s*10.5,68.16+.32*i,-.2*(i+1)
        for z in np.arange(76,79,.25):
            yield s*10.5,z,-5
    for z in np.arange(67,79,.25):
        yield 0,z,-5
    for a in np.linspace(0,2*pi,120,endpoint=False):
        yield 6*sin(a),Z+6*cos(a),0


def faults(tri):
    yield from blocked(tri[tri[:,:,2].max(1)>32]-[0,-4.55,0],((x,z,y+5) for x,z,y in route()))
