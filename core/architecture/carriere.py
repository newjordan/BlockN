"""La Carrière — suspended stone road through a cathedral tracing house."""
from math import pi, sin, cos
import numpy as np
from .cathedral import pointed_arc
from .loge import approach, Z
from .ribvault import web_courses
from .stone_routes import blocked

F = 13.45
SIDES = (-1,1)
STATIONS = (12,20,28,*range(36,97,6))


def extend(c):
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,Z+t),(w,h,d),quarry=tag)

    def rod(tag,a,b,r=.12,role='ridge'):
        c.rib(role,[(x,y,Z+t) for x,t,y in (a,b)],r,rigging=tag)

    approach(c,bed,3,pinnacles=False)
    # Parallel runway beams borne from outside so the sling traverses every bent.
    for x in STATIONS:
        for s in SIDES:
            t = s*(2.45 if x<36 else 3)
            if x<36:
                bed('standard',x,t,14.6,.76,.76,7.6)
            bed(('seat',x,s),x,(t+s)/2,21.8,.66,abs(t)-.6,.4,'pier_capital')
            rod(('brace',x,s),(x,t,19.1),(x,s*1.18,21.82),.16)
    for x,q in zip(STATIONS,STATIONS[1:]):
        for s in SIDES:
            bed(('rail',x,s),(x+q)/2,s,22.2,q-x,.38,.48,'ridge')
    # Ring-wheel carriage, two through axles and four chains beneath the cradle.
    for u in SIDES:
        x = 25+u
        rod(('axle',u),(x,-1.36,23.18),(x,1.36,23.18),.14)
        for s in SIDES:
            for i in range(16):
                a,b = i*pi/8,(i+1)*pi/8
                poly = [(r*cos(v),r*sin(v)) for r,v in ((.32,a),(.5,a),(.5,b),(.32,b))]
                c.plate('vault_boss',poly,.34,x,23.18,Z+s,wheel=(u,s))
                if i%2==0:
                    rod('spoke',(x,s,23.18),(x+.36*cos(a),s,23.18+.36*sin(a)),.064)
            rod(('chain',u,s),(x,s*.48,23.18),(x,s*.69,16.65),.065)
        bed(('saddle',u),x,0,16.45,.32,1.7,.28,'ridge')
    bed('cargo',25,0,16.73,2.8,1.22,1.45,'pier_capital')
    for s in SIDES:
        bed('tie',25,s*.48,23.02,2.5,.22,.32,'ridge')

    # Four high tracing bays continue into six progressively taller quarry bents.
    arc = pointed_arc(3,4,16)
    profile = [(1+p/3,25+h) for p,h in arc[:17]]
    for x in range(36,97,6):
        y = F-max(0,x-60)/3
        for s in SIDES:
            for t in (3*s,9*s):
                bed('pier',x,t,0,1.36,1.36,y)
                c.stack_member('transept',x,y,Z+t,.96,.96,24.5-y,'CYLINDER')
                bed('cap',x,t,24.5,1.42,1.42,.5,'pier_capital')
                if x<96:
                    c.window('aisle_window' if abs(t)==9 else 'nave_arcade',x+3,y,Z+t,6,25-y,.74,
                             lights=3,glazed=abs(t)==9 and x<60)
            for k in range(5):
                bed('spur',x,s*9.7,k*5,1.8-.2*k,2.4-.24*k,5)
            c.spire(x,25,Z+s*9.7,1.6,7,'pinnacle')
        if x<=60:
            for t in (-6,0,6):
                c.window('nave_arcade',x,0,Z+t,6,12.85,1.36,pi/2,glazed=False)
        if x in (36,60,96):
            for t in (-6,0,6):
                if t:
                    c.window('clerestory_frame',x,y,Z+t,6,25-y,.65,pi/2)
                else:
                    bed('header',x,0,24.35,.8,6,.65,'ridge')
                if x!=96:
                    bed('attic',x,t,25,.65,6,4.7)
                    c.plate('facade_gable',[(-3,0),(3,0),(0,5)],.65,x,29.7,Z+t,pi/2)
        if x==96:
            continue
        if x<60:
            for t in (-6,0,6):
                bed(('deck',x,t),x+3,t,12.85,6,6,.6,'floor')
                for course,m in web_courses(profile,3,Z+t-3,Z+t+3,.32):
                    c.mesh('vault_web',m.apply_translation((x+3,0,0)),construction='ashlar stack',unit='web',course=course)
                for s in SIDES:
                    c.rib('vault_rib',[(x+3+p,25+h,Z+t+s*p) for p,h in arc],.21,groin=(x,t,s))
                bed('boss',x+3,t,28.6,.84,.84,.7,'vault_boss')
                if t:
                    # Full size nested lancet templates on elevated plaster boards.
                    bed('board',x+3,t,F,4.9,5,.76,'pier_capital')
                    for r in (1.3,1.6,1.9,2.2):
                        c.rib('transept_roof',[(x+3+p,F+.77,Z+t-2+h) for p,h in pointed_arc(r,r*1.86,24)],.058)
                    for i in range(17):
                        rod('rule',(x+1+i*.25,t-2,F+.77),(x+1+i*.25,t-2.35,F+.77),.048)
            for s in SIDES:
                bed('eaves',x+3,s*9,25,6,.75,4.7)
                c.window("nave_arcade",x+3,0,Z+3*s,6,12.85,1.36,glazed=False)
        else:
            # Each flight cuts through to a level extraction bench on either hand.
            bed(('lip',x),x+.5,0,0,1,6,y,'floor')
            for i in range(10):
                bed(('step',x,i),x+1.18+.36*i,0,0,.36,6,y-.2*(i+1),'floor')
            bed(('rest',x),x+5.3,0,0,1.4,6,y-2,'floor')
            for s in SIDES:
                bed(('bench',x,s),x+3,s*6,0,6,6,y-2,'floor')
                for k in range(4):
                    for j in range(4-k):
                        bed(('rough',x,s,k,j),x+1.2+.94*j,s*6,y-2+.79*k,.89,3.8,.79,
                            'pier_capital' if k%2 else 'transept')
                for k in range(4):
                    rod('strut',(x+1.5*k,s*3,23),(x+1.5*(k+1),s*3,24.8),.15)
                bed('lintel',x+3,s*3,23,6,.52,.34,'ridge')
                bed('cornice',x+3,s*3,24.66,6,.52,.34,'ridge')
    for t in (-6,0,6):
        for s in SIDES:
            c.tiles('transept_roof',[(0,5),(s*3,0),(s*3,.4),(0,5.4)],24,48,29.7,Z+t,pi/2)


def route():
    for x in np.arange(8.5,60,.25):
        yield x,0,F
    for x in range(60,96,6):
        y = F-(x-60)/3
        yield x+.5,0,y
        for i in range(10):
            yield x+1.18+.36*i,0,y-.2*(i+1)
        for t in np.arange(-7,7.1,.25):
            yield x+5.15,t,y-2


def faults(tri):
    yield from blocked(tri[tri[:,:,0].max(1)>8]-[0,0,Z],route())
