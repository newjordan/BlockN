"""Curia — episcopal bridge, great synod and lower court of appeals."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .ribvault import web_courses
from .stone_routes import blocked


def extend(c):
    b, z = c.b, c.cross
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,b+y+h/2,z+t),(w,h,d),synod=tag)

    def order(tag,x,t,y,r,h,depth,angle,n):
        outer = pointed_arc(r,h,n)
        inner = pointed_arc(r-.48,h-.48,n)
        for i in range(2*n-1):
            a,d = i+int(i>=n), i+2+int(i>=n-1)
            c.plate('vault_rib',np.vstack((outer[a:d],inner[a:d][::-1])),depth,
                    x,b+y,z+t,angle,curia=(tag,x,t,i))

    # Three receding courses of cliff revetment carry the cathedral terrace.
    for i in range(3):
        bed('cliff',0,1,-10+3.2*i,32+2*(2-i),64+2*(2-i),3.2 if i<2 else 3.15,'foundation')
    bed('threshold',17,0,-.45,2,4,.45,'floor')
    for s in (-1,1):
        bed('return',17,s*2,0,2,.45,6)
    bed('return roof',17,0,6,2,4.5,.4,'aisle_roof')
    for j in range(5):
        x = 21+6*j
        bed(('crossing',j),x,0,-.5,6,5,.5,'floor')
        bed('lead',x,0,6,6,5,.4,'aisle_roof')
        for t in (-2,0,2):
            order('bridge',x,t,-4,3,3.5,1,0,12)
        for s in (-1,1):
            c.window('aisle_window',x,b,z+s*2.25,6,6,.5,lights=3)
            arc = pointed_arc(3,3.5,12)
            for i in range(24):
                a,h = arc[i]
                d,k = arc[i+1]
                poly = [(a,h),(d,k)]
                if k<3.5-1e-6:
                    poly.append((d,3.5))
                if h<3.5-1e-6:
                    poly.append((a,3.5))
                c.plate('wall_spandrel',poly,.8,x,b-4,z+s*2)
        bed('cutwater',x-3,0,-10,1,5.4,6)
        for s in (-1,1):
            bed('shaft',x-3,s*2.4,-10,.88,.88,16.5)
            c.spire(x-3,b+6.5,z+s*2.4,1.1,3,'pinnacle')
    bed('abutment',48,0,-10,1,5,6)
    bed('rock',63,0,-10,30,18,3.6)
    bed('cells',63,0,-6.4,30,18,.4,'floor')
    bed('pavement',63,0,-.5,30,18,.5,'floor')
    # Groins share their chord stations with both the webs and the bosses.
    def vault(x,t,r,y,h):
        arc = pointed_arc(r,h,16)
        profile = [(1+p/r,b+y+v) for p,v in arc[:17]]
        for course,m in web_courses(profile,r,z+t-3,z+t+3,.24):
            c.mesh('vault_web',m.apply_translation((x,0,0)),construction='ashlar stack',unit='web',course=course)
        for s in (-1,1):
            c.rib('vault_rib',[(x+p,b+y+v,z+t+s*p*3/r) for p,v in arc],.18,groin=(x,t,s,y))
        bed('boss',x,t,y+h-.36,.64,.64,.54,'vault_boss')

    for x in range(48,79,6):
        for t in (-9,-3,3,9):
            bed('foot',x,t,-6,1,1,.45)
            c.stack_member('transept',x,b-5.55,z+t,.82,.82,2.35,'CYLINDER')
            bed('capital',x,t,-3.36,1.22,1.22,.42,'pier_capital')
        order('great',x,0,13,9,7,.62,pi/2,28)
        for s in (-1,1):
            bed('respond',x,s*9,-6,1.1,1.12,20)
            c.spire(x,b+14,z+s*9,1.5,6,'pinnacle')
    for x in range(51,76,6):
        for t in (-6,0,6):
            vault(x,t,3,-3,2.21)
        # Rotate the great bay so its long axis spans the entire chamber.
        arc = pointed_arc(9,7,28)
        profile = [(1+p/9,b+13+v) for p,v in arc[:29]]
        for course,m in web_courses(profile,9,-3,3,.28):
            m.apply_transform([[0,0,1,x],[0,1,0,0],[-1,0,0,z],[0,0,0,1]])
            c.mesh('vault_web',m,construction='ashlar stack',unit='web',course=course)
        for s in (-1,1):
            c.rib('vault_rib',[(x+s*p/3,b+13+v,z+p) for p,v in arc],.24,groin=(x,0,s,13))
            c.window('nave_arcade',x,b-6,z+s*9,6,5.5,.62,glazed=False)
            if x!=63:
                bed('bank',x,s*9,-6,6,.45,5.5)
            c.window('aisle_window',x,b,z+s*9,6,7,.55,glazed=x!=51)
            c.window('clerestory_frame',x,b+7,z+s*9,6,6,.56,lights=3)
        bed('pendant',x,0,19.2,.9,.9,1,'vault_boss')
    for x in (48,78):
        for t in (-6,0,6):
            c.window('aisle_window',x,b-6,z+t,6,5.5,.6,pi/2)
            c.window('nave_arcade' if (x,t)==(48,0) else 'aisle_window',x,b,z+t,6,7,.56,pi/2,glazed=(x,t)!=(48,0))
            c.window('clerestory_frame',x,b+7,z+t,6,6,.56,pi/2,lights=3)
        c.plate('facade_gable',[(-9,0),(9,0),(9,6),(0,15),(-9,6)],.5,x,b+13,z,pi/2)
    for s in (-1,1):
        # Slate over the curved extrados; raised eaves clear its haunches.
        bed('attic',63,s*9,13,30,.48,6)
        c.tiles('transept_roof',[(0,9),(s*9,0),(s*9,.4),(0,9.4)],30,63,b+19,z,pi/2)
        bed('landing',50,s*10.5,-10,4,3,10)
        for i in range(30):
            bed(('stair',s,i),52.15+.3*i,s*10.5,-10,.3,3,9.8-.2*i,'floor')
        bed('landing',63.5,s*10.5,-10,5,3,4)
        bed('parapet',57,s*12,-10,18,.6,11)
        for x in (48,66):
            bed('stop',x,s*10.5,-10,.5,3,11)
        for j in range(3):
            t = s*(3.4+1.7*j)
            bed('tier',63,t,0,18,1.7,.18*(j+1))
            for i in range(12):
                x = 54.75+1.5*i
                y = .18*(j+1)
                bed('sedile',x,t,y,1.36,.74,.48)
                bed('arm',x-.68,t,y,.14,.84,.74,'pier_capital')
                bed('back',x,t+s*.34,y,1.36,.16,1.32)
                c.arch('rose_tracery',x,b+y+1.32,z+t+s*.34,1.35,1.15,.17,.11,cusped=True)
        for x in (51,57,69,75):
            bed('record table',x,s*6,-6,3,1,.85)
    for i in range(4):
        bed('tribunal',75.5,0,.18*i,5-.6*i,6-.6*i,.18)
    bed('cathedra',76,0,.72,1.65,1.4,.58,'pier_capital')
    bed('throne',76.7,0,.72,.3,1.4,3,'pier_capital')
    for x in (74.5,77):
        c.arch('rose_tracery',x,b+.72,z,3,6,.42,.32,pi/2,cusped=True)
        for s in (-1,1):
            if x==77:
                c.arch('rose_tracery',75.75,b+.72,z+s*1.35,2.5,6,.36,.25,cusped=True)
            c.spire(x,b+6.72,z+s*1.35,.67,2,'pinnacle')
    c.spire(75.75,b+6.72,z,3.25,6,'pinnacle')


def route():
    for x in np.arange(14,73,.25):
        yield x,0,0
    for s in (-1,1):
        for t in np.arange(0,10.6,.25):
            yield 51,s*t,0
            yield 63,s*t,-6
        for x in np.arange(51,52,.25):
            yield x,s*10.5,0
        for x in np.arange(61,63,.25):
            yield x,s*10.5,-6
        for i in range(30):
            yield 52.15+.3*i,s*10.5,-.2*(i+1)
    for x in np.arange(49,77,.25):
        yield x,0,-6


def faults(tri):
    yield from blocked(tri[tri[:,:,0].max(1)>13]-[0,-5.55,5.7024],((x,t,y+6) for x,t,y in route()))
