"""Cantoria: antiphonal west choir over paired processional barrels."""
import numpy as np
from .galilee import WEST, barrel

DECK = 7.29


def singers(c):
    def lay(part,x,v,w,d,y,h,role='transept'):
        c.ashlar(role,(x,y+h/2,WEST+v),(w,h,d),cantoria=part)

    lay('court',0,10,19,20,0,.45,'foundation')
    for i in range(3):
        lay('apron',0,-.2-.4*i,18,.4,0,.45-.15*i,'approach_step')
    lay('spine',0,8,.88,16,.45,2.8,'nave_pier')
    lay('choir',0,8,12,16,6.89,.4,'floor')
    lay('rail',0,15.85,12,.3,DECK,1,'sill')
    # Open singing arcade carries a glassless wheel: voices project to the square.
    for i in (-1,0,1):
        c.window('facade_gallery',4*i,DECK,WEST+c.t/2,4,4,c.t,glazed=False)
    c.rose_wall(0,DECK+4,WEST+c.t/2,12,11,glazed=False)
    c.plate('facade_gable',[(-6,0),(6,0),(0,5)],c.t,0,DECK+15,WEST+c.t/2)
    for s in (-1,1):
        barrel(c,s*3,0,16,3.25,3,3.64,True)
        lay('abutment',s*5.78,8,.44,16,.45,2.8,'nave_pier')
        for i in range(3):
            c.arch('west_portal',3*s,.45,WEST-.1-.2*i,5.12+.3*i,5.9+.26*i,.2,.2)
        # Two orders of diminishing buttresses clasp the screen and its triangular crest.
        for x,w,h in [(6.7,1.4,23),(8,1.2,15),(9.05,.9,8)]:
            lay('spur',s*x,.6,w,1.2,.45,h,'buttress_pier')
            lay('cap',s*x,.6,w+.12,1.4,.45+h,.25,'sill')
            c.plate('pinnacle',[(-w/2,0),(w/2,0),(0,3*w)],1.2,s*x,h+.7,WEST+.6)
        c.rib('ridge',[(0,DECK+20,WEST),(s*6,DECK+15,WEST)],.16)
        lay('landing',s*7.5,1.9,3,1.4,.45,DECK-.45)
        for i in range(38):
            v = 14-(i+.5)*.3
            h = .18*(i+1)
            lay(('rise',s,i),s*7.5,v,3,.3,.45,h,'approach_step')
            for x in (6.12,8.88):
                lay('cheek',s*x,v,.24,.3,.45+h,.92,'sill')
        lay('guard',s*8.88,1.9,.24,1.4,DECK,1,'sill')
        lay('rail',s*5.85,9.15,.3,13.1,DECK,1,'sill')
        # Raked choir stalls face a clear central conductor's walk.
        for j in range(3):
            lay(('rank',s,j),s*(2.55+1.3*j),9,1.3,9,DECK,.32*(j+1),'floor')
            for k in range(10):
                lay('seat',s*(2.95+1.3*j),4.95+k*.9,.5,.8,DECK+.32*(j+1),.44,'sill')


def faults(boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[0,0,WEST]
    def walk(x,v,y=.45):
        if ((lo<[x+.38,y+2,v+.13]) & (hi>[x-.38,y+.001,v-.13])).all(1).any():
            yield 'blocked',x,v
        if not ((abs(hi[:,1]-y)<1e-5) & (lo[:,0]<=x+1e-5) & (hi[:,0]>=x-1e-5)
                & (lo[:,2]<=v+1e-5) & (hi[:,2]>=v-1e-5)).any():
            yield 'missing',x,v
    for s in (-1,1):
        for v in np.arange(.2,17,.25):
            yield from walk(3*s,v)
        for x in np.arange(0,7.51,.25):
            yield from walk(s*x,17)
            yield from walk(s*x,1.9,DECK)
        for v in np.arange(14.15,17,.25):
            yield from walk(s*7.5,v)
        for i in range(38):
            yield from walk(s*7.5,13.85-.3*i,.45+.18*(i+1))
        for j in range(3):
            yield from walk(s*(2.3+1.3*j),9,.32*(j+1)+DECK)
    for v in np.arange(1,15.5,.25):
        yield from walk(0,v,DECK)
    for v in np.arange(17,22,.25):
        yield from walk(0,v)
    cy = DECK+4+11*.57
    if ((lo<[.38,cy+.38,1]) & (hi>[-.38,cy-.38,-.1])).all(1).any():
        yield 'blind eye'
