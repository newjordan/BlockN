"""Les Grandes Orgues de Saint-Blaise: six descending wind houses."""
from math import pi
import numpy as np
from .galilee import WEST, barrel
from .stone_routes import blocked

Z = -27
F = 13.45


def flights():
    for j in range(3):
        yield j, 6+12*j, F-4*j, 25 if j==2 else 20


def extend(c):
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,Z-t),(w,h,d),soufflet=tag)

    # A high processional vessel passes below the pierced music screen.
    bed('road',0,12,0,12,24,.45,'floor')
    barrel(c,0,Z-24-WEST,24,28,6,8)
    barrel(c,0,Z-12-WEST,12,5.25,6,7.6,flat=True)
    bed('loft',0,6,12.85,12,12,.6,'floor')
    c.window('west_portal',0,.45,Z-24,12,12,.8,glazed=False)
    c.rose_wall(0,12.45,Z-24,12,15.55)
    bed("tympanum",0,24,28,12,.7,3.3)
    for s in (-1,1):
        bed(("apron",s),s*44,10,0,4,4,.45,"floor")
        for t in range(0,25,4):
            bed('pier',s*6,t,.45,1,1,27.55)
            c.spire(s*6,28,Z-t,1.6,7,'pinnacle')
            if t<24:
                if t>=12:
                    c.window('aisle_window',s*6,.45,Z-t-2,4,13,.64,pi/2)
                else:
                    bed('haunch',s*6,t+2,.45,.68,4,12.4)
                c.window('nave_arcade',s*6,F,Z-t-2,4,7.55,.65,pi/2,glazed=t>=12)
                c.window('clerestory_frame',s*6,21,Z-t-2,4,7,.62,pi/2,lights=3)
        bed(('tower',s),s*8,-1.75,F-.6,4,3.5,.6,'floor')
        for j,a,y,n in flights():
            x = s*(a+6)
            spring = y+7.55
            barrel(c,x,Z-12-WEST,12,spring,6,8)
            # A full-height machine bed beside a recessed stair trench.
            bed(('mill',s,j),x,4.25,0,12,8.5,y,'floor')
            run = n*.26
            bed(('landing',s,j),s*(a+6-run/2),10.25,0,12-run,3.5,y,'floor')
            for i in range(n):
                bed(('step',s,j,i),s*(a+12-run+.13+.26*i),10.25,0,.26,3.5,y-.2*(i+1),'floor')
            for t in (0,12):
                for dx in (-4,0,4):
                    c.window('aisle_window',x+dx,y,Z-t,4,5.05,.68,glazed=not (j==0 and t==0 and dx==-4*s))
                    bed('corbel',x+dx,t,0,3.98,.95,y)
                c.rose_wall(x,spring-2.5,Z-t,6,5.8)
                for dx in (-4.5,4.5):
                    c.window('clerestory_frame',x+dx,spring-2.5,Z-t,3,5.8,.62,lights=2)
                bed('spur',s*(a+12),t,0,1.35,1.5,spring)
                c.spire(s*(a+12),spring,Z-t,2,7,'pinnacle')
            for t in (2,6,10):
                u = s*(a+12)
                low = y-.2*n
                c.window('nave_arcade',u,low,Z-t,4,spring-low,.62,pi/2,glazed=j==2 and t!=10)
                if t!=10:
                    bed('seat',u,t,0,.7,4,low)
            # Four wedge reservoirs share a manifold; stepped risers meet
            # the next higher collector on its outer end.
            bed(('collector',s,j),x,5.9,y,12,.72,.72,'ridge')
            if j:
                bed(('riser',s,j),s*(a+.36),5.9,y+.72,.72,.72,4,'ridge')
            for k in range(4):
                u = x+s*(k-1.5)*2.65
                for i in range(9):
                    # Profile local X points west along the folds.
                    c.plate('vault_boss',[(0,.25*i),(3.4,.06*i),(3.4,.06*(i+1)),(0,.25*(i+1))],
                            2,u,y,Z-2.14,pi/2,fold=(s,j,k,i))
                    c.rib('pier_capital',[(u-1.05,y+.25*i,Z-2.14),(u+1.05,y+.25*i,Z-2.14)],.055)
                c.rib('ridge',[(u,y+2.25,Z-2.14),(u,y+.54,Z-5.54)],.13)
                bed('rod',u,2.4,y+2.1,.12,.12,2.4,'pier_capital')
                bed('lever',u,4.4,y+4.5,.2,5,.24,'ridge')
                bed('pull',u,6.8,y+.85,.07,.07,3.65,'pier_capital')
            bed('beam',x,4.4,y+4.14,12,.38,.36,'ridge')
            for dx in (-5.7,5.7):
                bed('post',x+dx,4.4,y,.38,.38,4.14,'ridge')
    for s in (-1,1):
        bed("chest",s*3.55,5,F,4.9,2,1,"ridge")
        bed("feed",s*1.25,5,F+1,.3,2,2.2,"ridge")
    c.arch("nave_arcade",0,F,Z-5,2.2,3.2,2,.22)
    bed("header",0,5,F+3.2,2.8,2,.48,"pier_capital")
    for bank in range(-2,3):
        x = 2.2*bank
        h = (9,7,10)[abs(bank)]
        base = F+(3.68 if bank==0 else 1)
        for k in range(-3,4):
            u = x+.29*k
            height = h-.54*abs(k)
            c.stack_member('vault_rib',u,base,Z-5,.25,.25,height,'CYLINDER',rank=(bank,k))
            bed('mouth',u,5.12,base+.6,.18,.06,.21,'vault_boss')
            for dy in (.1,.95,height-.12):
                c.add('pier_capital',(u,base+dy,Z-5),(.28,.12,.28),'CYLINDER',radius=.14,height=.12)
        c.arch('rose_tracery',x,base,Z-5.6,2.2,h+1.8,.32,.17,cusped=True)
    for i in range(12):
        c.arch('rose_tracery',i-5.5,F,Z-11.8,1,1.6,.28,.12,cusped=True)
    bed('rail',0,11.8,F+1.6,12,.36,.23,'pier_capital')


def route():
    for t in np.arange(1,24,.25):
        yield 0,t,.45
    for t in np.arange(1.5,10,.25):
        yield 0,t,F
    for x in np.arange(-6,6.1,.25):
        yield x,10,F
    for s in (-1,1):
        for x in np.arange(42,46,.25):
            yield s*x,10,.45
        for t in np.arange(-3,1.6,.25):
            yield s*8,t,F
        for x in np.arange(0,8,.25):
            yield s*x,1.5,F
        for j,a,y,n in flights():
            for x in np.arange(a,a+12-.26*n,.25):
                yield s*x,10,y
            for i in range(n):
                yield s*(a+12-.26*n+.13+.26*i),10,y-.2*(i+1)
            for t in np.arange(7.6,10,.25):
                yield s*(a+2),t,y
            for x in np.arange(a+2,a+11,.25):
                yield s*x,7.6,y


def faults(tri):
    yield from blocked((tri[tri[:,:,2].min(1)<Z+4]-[0,0,Z])*[1,1,-1],route())
