"""Saint-Cécile: a wind bridge between the west towers above a processional nave."""
from math import pi
import numpy as np
from .galilee import barrel, WEST
from .stone_routes import blocked

F = 13.45
Z = -27


def extend(c):
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,Z-t),(w,h,d),orgue=tag)

    bed('pave',0,21,0,25,42,.45,'floor')
    barrel(c,0,Z-42-WEST,42,24,6,7.6)
    for s in (-1,1):
        for t in range(0,43,6):
            for x,h in ((6,24),(12,19)):
                c.stack_member('nave_pier',s*x,.45,Z-t,1,1,h-.45,'CYLINDER')
                bed('cap',s*x,t,h-.45,1.4,1.4,.45,'pier_capital')
            bed('spur',s*12.55,t,0,1.22,1.26,21)
            c.spire(s*12.55,21,Z-t,1.6,6,'pinnacle')
            c.arch('nave_arcade',s*9,19,Z-t,6,5,.75,.55)
        for t in range(3,42,6):
            for x in (6,12):
                c.window('nave_arcade',s*x,.45,Z-t,6,12.4,.68,pi/2,glazed=x==12)
                bed('string',s*x,t,12.85,.78,6,.6)
                c.window('clerestory_frame',s*x,F,Z-t,6,5.55,.55,pi/2,glazed=x==12)
            c.window('clerestory_frame',s*6,19,Z-t,6,5,.55,pi/2,lights=3)
            c.tiles('aisle_roof',[(0,5),(6*s,0),(6*s,.34),(0,5.34)],6,s*6,19,Z-t)
        bed(('tower',s),s*8,-1.75,F-.6,4,3.5,.6,'floor')
        bed(('gallery',s),s*9,4.5,F-.6,6,9,.6,'floor')
        for i in range(65):
            bed(('step',s,i),s*9,15.175+.35*i,.45,3,.35,13-.2*i,'floor')
        # Three wedge bellows feed each end of a common trunk. Fold ribs fan
        # about the inner hinge; the high leaf links to a pivoted treadle.
        for i in range(3):
            t = 1.6+2.55*i
            for j in range(7):
                y = .24*j
                c.plate('ridge' if j in (0,6) else 'pier_capital',
                        [(0,.06*j),(s*2.5,y),(s*2.5,y+.09),(0,.06*j+.06)],
                        1.7,s*8.7,F,Z-t,leaf=(s,i,j))
            for j in range(6):
                c.plate('vault_boss',[(0,.06*j),(s*2.5,.24*j),(s*2.5,.24*j+.24),(0,.06*j+.06)],
                        1.58,s*8.7,F,Z-t)
            bed('pivot',s*10,t,F,.4,.42,.33,'ridge')
            c.rib('ridge',[(s*8.4,F+.13,Z-t),(s*11.4,F+.59,Z-t)],.11,treadle=(s,i))
            bed('link',s*11.15,t,F+.52,.12,.13,.98,'pier_capital')
        bed('duct',s*8.48,6,F,.46,12,.55,'ridge')
        bed('riser',s*8.48,11.5,F+.55,.46,.4,1.7,'ridge')
        bed('feed',s*6.99,11.5,F+2.25,2.98,.4,.42,'ridge')
        bed('bearing',s*6,12,.45,1,6,8.4)
        bed('bearing',s*12,12,.45,1,6,8.4)
        for t in (3,9):
            c.window('nave_arcade',s*9,.45,Z-t,6,12.4,.7,glazed=False)
    # Parallel pointed orders carry the three wind chests and rear walk.
    barrel(c,0,Z-15-WEST,6,5.25,6,7.6,flat=True)
    for x in (-9,9):
        barrel(c,x,Z-15-WEST,6,8.85,3,4,flat=True)
    bed('bridge',0,12,12.85,24,6,.6,'floor')
    for j in range(3):
        y,t = F+.85*j,12.6-.94*j
        bed(('chest',j),0,t,F,11,.94,y+.85-F,'ridge')
        for k in range(-16,17):
            x = k*.32
            h = (4+4*abs(np.cos(k*pi/8))+3*j)*(1-.17*abs(k)/16)
            base = y+.85
            c.stack_member('vault_rib',x,base,Z-t,.272,.272,h,'CYLINDER',pipe=(j,k))
            for dy in (.12,.84,h-.13):
                c.add('pier_capital',(x,base+dy,Z-t),(.31,.12,.31),'CYLINDER',radius=.155,height=.12)
            bed('mouth',x,t+.129,base+.62,.18,.05,.15,'vault_boss')
    for s in (-1,1):
        for i in range(12):
            c.arch('rose_tracery',i-5.5,F,Z-12-s*2.86,1,1,.25,.13,cusped=True)
        bed('rail',0,12+s*2.86,F+1,12,.3,.2,'pier_capital')
    c.window('nave_arcade',0,.45,Z-42,12,10,.9,glazed=False)
    c.rose_wall(0,10.45,Z-42,12,13.55)


def route():
    for t in np.arange(1,41,.25):
        yield 0,t,.45
    for x in np.arange(-9,9.1,.25):
        yield x,39,.45
        yield x,13.9,F
    for s in (-1,1):
        for i in range(65):
            yield s*9,15.175+.35*i,F-.2*i
        for t in np.arange(37.9,39,.25):
            yield s*9,t,.45
        for t in np.arange(-3,14,.25):
            yield s*7.5,t,F
        for t in np.arange(13.9,15,.25):
            yield s*9,t,F


def faults(tri):
    local = tri[tri[:,:,2].min(1)<Z+4]
    yield from blocked((local-[0,0,Z])*[1,1,-1],route())
