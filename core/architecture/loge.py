"""La Loge — a west tower building yard and its setting-out loft."""
from math import pi, cos, sin
import numpy as np
from .cathedral import pointed_arc
from .ribvault import web_courses
from .stone_routes import blocked

Z = -23.648


def extend(c):
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,Z+t),(w,h,d),loge=tag)

    def rod(tag,a,b,r,role='ridge'):
        c.rib(role,[(x,y,Z+t) for x,t,y in (a,b)],r,rig=tag)

    approach(c,bed,4)
    bed('yard',59,0,0,32,20,.45,'floor')
    bed('plaster',59,0,12.85,30,18,.6,'floor')
    arc = pointed_arc(3,3.6,16)
    profile = [(1+p/3,8.95+h) for p,h in arc[:17]]
    for x in range(44,75,6):
        for t in (-9,-3,3,9):
            bed('base',x,t,.45,1.5,1.5,.62)
            c.stack_member('transept',x,1.07,Z+t,1,1,7.38,'CYLINDER')
            bed('cap',x,t,8.45,1.54,1.54,.5,'pier_capital')
        for s in (-1,1):
            bed('buttress',x,s*9,.45,1.1,1.35,22)
            c.spire(x,22.45,Z+s*9,1.6,6,'pinnacle')
            rod('principal',(x,s*9,22.45),(x,0,31.45),.28)
        bed('tie',x,0,22.15,.58,18,.55,'ridge')
    for x in range(47,74,6):
        for t in (-6,0,6):
            for course,m in web_courses(profile,3,Z+t-3,Z+t+3,.3):
                c.mesh('vault_web',m.apply_translation((x,0,0)),construction='ashlar stack',unit='web',course=course)
            for s in (-1,1):
                c.rib('vault_rib',[(x+p,8.95+h,Z+t+s*p) for p,h in arc],.22,carving=(x,t,s))
            bed('boss',x,t,12.08,.81,.81,.62,'vault_boss')
            if t and (x,t)!=(47,6):
                bed('bench',x,t,.45,3.4,1.7,.94)
                c.stack_member('pier_capital',x,1.39,Z+t,1.4,1.4,.56,'CYLINDER')
                c.spire(x,1.95,Z+t,1.55,2.6,'pinnacle')
        for s in (-1,1):
            c.window('nave_arcade',x,.45,Z+s*9,6,8.5,.65,glazed=False)
            c.window('clerestory_frame',x,8.95,Z+s*9,6,3.9,.54)
            c.window('aisle_window',x,13.45,Z+s*9,6,9,.62,lights=3,
                     glazed=(x,s) not in [(71,1),(59,-1)])
    for x in (44,74):
        for t in (-6,0,6):
            c.window('aisle_window',x,.45,Z+t,6,12.4,.7,pi/2,lights=3)
            c.window('aisle_window',x,13.45,Z+t,6,9,.7,pi/2,glazed=(x,t)!=(44,0))
        c.plate('facade_gable',[(-9,0),(9,0),(0,9)],.6,x,22.45,Z,pi/2)
    for s in (-1,1):
        c.tiles('transept_roof',[(0,9),(s*9,0),(s*9,.38),(0,9.38)],30,59,22.45,Z,pi/2)
    # Exterior rising stair between opposing delivery doors.
    bed('bottom',46.5,11,0,5,4,.45,'floor')
    bed('head',72,11,0,4.4,4,13.45,'floor')
    for i in range(65):
        x,y = 49.16+.32*i,.65+.2*i
        bed(('step',i),x,11,0,.32,4,y,'floor')
        for t in (9.25,12.75):
            bed('guard',x,t,y,.32,.4,1.16)
    # Twelve tangent compass circles around a central sixfoil, flush dark inlay.
    def circle(x,t,r,n):
        c.rib('transept_roof',[(x+r*cos(a),13.4,Z+t+r*sin(a)) for a in np.arange(n)*2*pi/n],.055,True,scribe=(x,t,r))
    for r in (1,2.8,5.25,5.6):
        circle(59,0,r,72)
    for i in range(12):
        a = i*pi/6
        circle(59+4*cos(a),4*sin(a),4*sin(pi/12),24)
        if i%2==0:
            circle(59+1.8*cos(a),1.8*sin(a),.9,24)
        a += pi/12
        rod('ray',(59+cos(a),sin(a),13.4),(59+5.6*cos(a),5.6*sin(a),13.4),.055,'transept_roof')
    # Outboard treadwheel: annular cheeks, shared planks, winding axle and jib.
    bed('crane base',59,-12,0,12,6,13.45)
    for t in (-11,-14):
        for s in (-1,1):
            rod('trestle',(59+s*2,t,13.45),(59,t,17),.22)
    rod('axle',(59,-10.5,17),(59,-15.6,17),.33)
    for i in range(48):
        a,b = i*pi/24,(i+1)*pi/24
        for t,d,r in [(-11.5,.22,2.72),(-13.5,.22,2.72),(-12.055,.89,2.97),(-12.945,.89,2.97)]:
            poly = [(u*cos(v),u*sin(v)) for u,v in ((r,a),(3.15,a),(3.15,b),(r,b))]
            c.plate('ridge',poly,d,59,17,Z+t,wheel=(t,i))
            if d<.3 and i%4==0:
                rod('spoke',(59,t,17),(59+2.8*cos(a),t,17+2.8*sin(a)),.13)
    for s in (-1,1):
        rod('mast',(59+s*4,-14,13.45),(59,-14,23),.27)
        rod('stay',(59+s*4,-10,13.45),(59,-14,23),.17)
    rod('jib',(59,-10,23),(59,-21,23),.35)
    rod('brace',(59,-14,19),(59,-20,23),.24)
    for a,b in [((59,-15,17),(59,-15,23)),((59,-15,23),(59,-20,23)),((59,-20,23),(59,-20,9))]:
        rod('rope',a,b,.084)
    for s in (-1,1):
        rod('sling',(59,-20,9),(59+s*1.4,-20,7),.1)
    bed('load',59,-20,6,3,1.65,1,'pier_capital')


def route():
    for x in np.arange(8.5,50,.25):
        yield x,0,13.45
    for t in np.arange(0,7.1,.25):
        yield 50,t,13.45
        yield 50,-t,13.45
    for x in np.arange(50,71,.25):
        yield x,7,13.45
        if x<=59:
            yield x,-7,13.45
    for t in np.arange(7,11.1,.25):
        yield 71,t,13.45
        yield 59,-t,13.45
    for i in range(65):
        yield 49.16+.32*i,11,.65+.2*i
    for x in np.arange(47,49,.25):
        yield x,11,.45
        yield x+23,11,13.45
    for t in np.arange(0,11.1,.25):
        yield 47,t,.45
    for x in np.arange(47,73,.25):
        yield x,0,.45


def faults(tri):
    yield from blocked(tri[tri[:,:,2].min(1)<Z+12]-[0,0,Z],route())


def approach(c,bed,spans,*,pinnacles=True):
    # Split each pointed order around a single two-chord key.
    bed('tower',10,0,12.86,4,4,.59,'floor')
    for j in range(spans+1):
        x = 12+8*j
        bed('pier',x,0,0,1.6,5,7)
        for s in (-1,1):
            bed('spur',x,s*2.45,0,1,1,14.6)
            if pinnacles:
                c.spire(x,14.6,Z+s*2.45,1.12,4,'pinnacle')
        if j==spans:
            break
        bed(('road',j),x+4,0,12.85,8,4.8,.6,'floor')
        outer,inner = (pointed_arc(4-r,5.85-r,24) for r in (0,.48))
        for t in (-1.8,-.6,.6,1.8):
            for i in range(47):
                a,b = i+int(i>=24),i+2+int(i>=23)
                c.plate('vault_rib',np.vstack((outer[a:b],inner[a:b][::-1])),1.2,
                        x+4,7,Z+t,viaduct=(j,t,i))
        for s in (-1,1):
            c.plate('wall_spandrel',np.vstack((outer[:25]*[s,1],[-4*s,5.85])),4.8,x+4,7,Z)
            for k in range(8):
                c.arch('rose_tracery',x+k+.5,13.45,Z+s*2.2,1,1.08,.32,.15,cusped=True)
            bed('rail',x+4,s*2.2,14.53,8,.4,.22,'pier_capital')
