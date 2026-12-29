"""Les Cierges — paired climbing wax walks and the great wheel of light."""
from math import pi, sin, cos
import numpy as np
from .cathedral import pointed_arc
from .historic import sector_mesh
from .loge import Z, approach
from .ribvault import web_courses
from .stone_routes import blocked

SIDES = (-1,1)
F = 13.45


def extend(c):
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,Z+t),(w,h,d),wax=tag)

    def ring(tag,x,z,y,r,w,h,n,role):
        for i in range(n):
            m = sector_mesh(x,z,r-w,r,i*2*pi/n,(i+1)*2*pi/n,y,y+h)
            c.mesh(role,m,hoop=tag,index=i)

    # Four slings from the crossing quoins; alternating tall paschal lights.
    for s in SIDES:
        for u in SIDES:
            c.rib('ridge',[(s*2.68,20,c.cross+u*2.68),(s*1.24,10,c.cross+u*1.24)],.063,sling=(s,u))
    for j,y in enumerate((9.2,9.94)):
        ring(('crown',j),0,c.cross,y,1.88,.25,.17,32,'vault_boss')
    for k in range(32):
        a = k*pi/16
        x,z = 1.75*cos(a),c.cross+1.75*sin(a)
        c.stack_member('ridge',x,9.37,z,.12,.12,.57,'CYLINDER')
        c.stack_member('pier_capital',x,10.11,z,.17,.17,.68+.38*(k%2),'CYLINDER')
        c.spire(x,10.79+.38*(k%2),z,.16,.32,'vault_boss')

    approach(c,bed,3)
    arc = pointed_arc(3,4,16)
    profile = [(1+p/3,26.45+h) for p,h in arc[:17]]
    for x in range(36,73,6):
        for t in range(-15,16,6):
            bed('foot',x,t,0,2,2,2)
            bed('pier',x,t,2,1.4,1.4,6)
            if x<72:
                c.window('nave_arcade',x+3,8,Z+t,6,4.85,1.4,glazed=False)
            if abs(t)==15:
                for j in range(5):
                    bed('spur',x,t*1.05,5.3*j,2-.2*j,2.8-.28*j,5.3)
                c.spire(x,26.5,Z+t*1.05,1.68,8,'pinnacle')
            c.stack_member('transept',x,F,Z+t,.96,.96,12.45,'CYLINDER')
            if x==66 and t<15:
                c.window('nave_arcade',x,F,Z+t+3,6,8.4,.88,pi/2,glazed=False)
            if x==60 and abs(t) in (9,15):
                c.window('nave_arcade',63,F,Z+t,6,8.4,.88,glazed=False)
            bed('impost',x,t,25.9,1.46,1.46,.55,'pier_capital')
            if t<15:
                c.window('nave_arcade',x,8,Z+t+3,6,4.85,1.4,pi/2,glazed=False)
    for x in range(39,72,6):
        for t in range(-12,13,6):
            bed(('deck',x,t),x,t,12.85,6,6,.6,'floor')
            for course,m in web_courses(profile,3,Z+t-3,Z+t+3,.32):
                c.mesh('vault_web',m.apply_translation((x,0,0)),construction='ashlar stack',unit='web',course=course,cell=(x,t))
            for s in SIDES:
                c.rib('vault_rib',[(x+p,26.45+h,Z+t+s*p) for p,h in arc],.22,dipper=(x,t,s))
            bed('boss',x,t,30,.84,.84,.68,'vault_boss')
            if x==69 or (x==63 and abs(t)==12):
                bed(('loft',x,t),x,t,21.85,6,6,.6,'floor')
                if x==69 and abs(t)<12:
                    bed('rail',66.2,t,22.45,.4,6,1.15)
                    bed('rack',71,t,22.45,.7,5,.75,'ridge')
                    for i in range(-6,7):
                        c.stack_member('pier_capital',71,23.2,Z+t+i*.36,.22,.22,1.7,'CYLINDER')
            if abs(t)!=6 or x in (39,69):
                continue
            # Deep hollow dipping pots beneath suspended circular wick carriers.
            bed('hearth',x,t,F,3.5,3.5,.6)
            for j in range(3):
                ring((x,t,j),x,Z+t,14.05+.52*j,1.54,.23,.52,20,'ridge' if j!=1 else 'vault_boss')
            c.stack_member('vault_boss',x,14.05,Z+t,1.2,1.2,1.27,'CYLINDER')
            for j in range(2):
                ring((x,t,4+j),x,Z+t,14.05+.635*j,1.31,.71,.635,20,'vault_boss')
            ring((x,t,3),x,Z+t,19,.99,.16,.16,20,'ridge')
            c.rib('ridge',[(x,21,Z+t),(x,30,Z+t)],.09)
            for i in range(20):
                a = i*pi/10
                q,z = x+.91*cos(a),Z+t+.91*sin(a)
                c.stack_member('pier_capital',q,16.2,z,.14,.14,2.8,'CYLINDER')
                if not i%5:
                    c.rib('ridge',[(q,19.16,z),(x,21,Z+t)],.065,bridle=(x,t,i))
        for s in SIDES:
            c.window('aisle_window',x,F,Z+s*15,6,13,.7,lights=3)
    for t in range(-12,13,6):
        for x in (36,72):
            c.window('clerestory_frame',x,F,Z+t,6,13,.7,pi/2,lights=3,glazed=(x,t)!=(36,0))
            c.plate('facade_gable',[(-3,0),(3,0),(0,5)],.65,x,30.95,Z+t,pi/2)
            bed('attic',x,t,26.45,.65,6,4.5)
        for s in SIDES:
            c.tiles('transept_roof',[(0,5),(s*3,0),(s*3,.42),(0,5.42)],36,54,30.95,Z+t,pi/2)
    for s in SIDES:
        bed('return',54,s*15,26.45,36,.72,4.5)
        for j in range(3):
            x,y = 42+j*6,F+j*3
            for i in range(15):
                q,h = x+.16+i*.32,y+.2*(i+1)
                bed(('step',s,j,i),q,12*s,F,.32,4,h-F,'floor')
                for u in SIDES:
                    bed('guard',q,12*s+u*1.8,h,.32,.4,1.1)
            bed(('rest',s,j),x+5.4,12*s,F,1.2,4,y+3-F,'floor')
            for u in SIDES:
                bed('guard',x+5.4,12*s+u*1.8,y+3,1.2,.4,1.1)
        bed('rail',63,s*9.2,22.45,6,.4,1.15)


def route():
    for x in np.arange(8.5,71,.25):
        yield x,0,F
    for t in np.arange(-12,12.1,.25):
        yield 39,t,F
        yield 69,t,F+9
    for s in SIDES:
        for x in np.arange(39,42,.25):
            yield x,s*12,F
        for j in range(3):
            for i in range(15):
                yield 42.16+j*6+i*.32,s*12,F+j*3+.2*(i+1)
            yield 47.4+j*6,s*12,F+j*3+3
        for x in np.arange(60,69,.25):
            yield x,s*12,F+9


def faults(tri):
    yield from blocked(tri[tri[:,:,0].max(1)>8]-[0,0,Z],route())
