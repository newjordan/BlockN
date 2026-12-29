"""Notre-Dame d'Airain: a descending bell choir in four pitched roofs."""
from math import pi, tau
import numpy as np
from .cathedral import pointed_arc
from .historic import sector_mesh
from .loge import approach, Z
from .ribvault import web_courses
from .stone_routes import blocked

F = 13.45
# Lip, sound bow, waist, shoulder and crown. Inside follows the outer curve.
PROFILE = (1.48,1.52,1.34,1.19,1.08,1,.95,.91,.88,.86,.81,.56,.22)


def extend(c):
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,Z+t),(w,h,d),airain=tag)

    def rod(tag,a,b,r):
        c.rib('ridge',[(x,y,Z+t) for x,t,y in (a,b)],r,derrick=tag)

    def bell(x,t,y,k,cope=False):
        for j,(r,R) in enumerate(zip(PROFILE,PROFILE[1:])):
            for i in range(24):
                a = (i+.5*(j%2))*tau/24
                for layer in range(1+int(cope)):
                    inset = .16 if not layer else 0
                    extra = .29 if layer else 0
                    m = sector_mesh(x,Z+t,k*(r-inset),k*(r+extra),a,a+tau/24,
                                    y+.2*k*j,y+.2*k*(j+1),k*(R-inset),k*(R+extra))
                    role = 'transept' if layer else 'vault_boss' if j in (1,8,10) else 'pier_capital'
                    c.mesh(role,m,casting=(x,t,j,layer),sector=i,construction='ashlar stack',unit='drum')
        bed(('crown',x,t),x,t,y+2.4*k,.62*k,.62*k,.24*k,'vault_boss')
        if not cope:
            rod('canons',(x-.21*k,t,y+2.63*k),(x,t,y+3*k),.08*k)
            rod('canons',(x+.21*k,t,y+2.63*k),(x,t,y+3*k),.08*k)

    approach(c,bed,2,pinnacles=False)
    # Slewing jib over the bridge: suspended bell centred inside the tower arch.
    bed('plinth',20,3.3,0,2.4,2.3,15.2)
    c.stack_member('pier_capital',20,15.2,Z+3.3,1.2,1.2,8.6,'CYLINDER')
    for y in (15.2,19.9,23.5):
        bed('collar',20,3.3,y,1.38,1.38,.3,'vault_boss')
    rod('jib',(10,0,20),(24,4.62,20),.32)
    for x in (10,14,24):
        rod('stay',(20,3.3,23.6),(x,.33*(x-10),20),.13)
    rod('knee',(20,3.3,15.4),(14,1.32,20),.22)
    bed('ballast',23.5,4.455,17.8,1.9,1.8,2.2)
    bell(10,0,16,.86)
    rod('fall',(10,0,18.58),(10,0,20),.09)

    arc = pointed_arc(3,4,16)
    for n in range(8):
        x,y = 28+6*n,F-1.2*n
        spring = 21-2.4*(n//2)
        bed(('landing',n),x+1.8,0,0,3.6,6,y,'floor')
        for i in range(6):
            bed(('step',n,i),x+3.8+.4*i,0,0,.4,6,y-.2*(i+1),'floor')
        for s in (-1,1):
            t = s*6
            # Four retaining walls enclose a real recessed casting floor.
            bed(('apron',n,s),x+.8,t,0,1.6,6,y,'floor')
            bed('back',x+5.8,t,0,.4,6,y)
            for sign in (-1,1):
                bed('rim',x+3.6,t+sign*2.5,0,4,1,y)
            bed(('pit',n,s),x+3.6,t,0,4,4,y-2.55,'floor')
            bell(x+3.6,t,y-2.55,.78+.03*n,s==1)
            c.window('aisle_window',x+3,y,Z+s*9,6,spring-y,.72,lights=3)
            c.window('nave_arcade',x+3,y,Z+s*3,6,spring-y,.65,glazed=False)
        for u in ([x,x+6] if n==7 else [x]):
            top = spring+ (2.4 if n and n%2==0 else 0)
            for t in (-9,-3,3,9):
                bed('foot',u,t,0,1.14,1.14,y)
                c.stack_member('transept',u,y,Z+t,.96,.96,top-y-.5,'CYLINDER')
                bed('capital',u,t,top-.5,1.4,1.4,.5,'pier_capital')
                if abs(t)==9:
                    for i in range(4):
                        bed('spur',u,t*1.1,i*top/4,1.8-.2*i,2.6-.4*i,top/4)
                    c.spire(u,top,Z+t*1.1,1.65,7,'pinnacle')
        profile = [(1+p/3,spring+h) for p,h in arc[:17]]
        for t in (-6,0,6):
            for course,m in web_courses(profile,3,Z+t-3,Z+t+3,.32):
                c.mesh('vault_web',m.apply_translation((x+3,0,0)),construction='ashlar stack',unit='web',course=course)
            for s in (-1,1):
                c.rib('vault_rib',[(x+3+p,spring+h,Z+t+s*p) for p,h in arc],.21,air_rib=(n,t,s))
            bed('boss',x+3,t,spring+3.6,.88,.88,.72,'vault_boss')
            for u in ([x,x+6] if n==7 else [x]):
                if u in (28,76):
                    c.window('aisle_window' if t else 'nave_arcade',u,y-(1.2 if u==76 else 0),Z+t,6,spring-y+(1.2 if u==76 else 0),.74,pi/2,glazed=bool(t))
                if n%2==0 or u==76:
                    bed('gable',u,t,spring,.65,6,4.5 if u in (28,76) else 6.9)
        for s in (-1,1):
            bed('attic',x+3,s*9,spring,6,.72,4.5)
            c.tiles('transept_roof',[(0,7),(s*9,0),(s*9,.42),(0,7.42)],6,x+3,spring+4.5,Z,pi/2)
        if n%2==0:
            for u in ([x,x+12] if n==0 else [x+12]):
                c.plate('facade_gable',[(-9,0),(9,0),(0,7)],.62,u,spring+4.5,Z,pi/2)
    bed('exit',77,0,0,2,6,F-9.6,'floor')


def route():
    for x in np.arange(8.5,28,.25):
        yield x,0,F
    for n in range(8):
        x,y = 28+6*n,F-1.2*n
        for t in np.arange(-7,7.1,.25):
            yield x+1.2,t,y
        for i in range(6):
            yield x+3.8+.4*i,0,y-.2*(i+1)
    yield 77,0,F-9.6


def faults(tri):
    yield from blocked(tri[tri[:,:,0].max(1)>8]-[0,0,Z],route())
