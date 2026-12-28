"""Lucerna: open crossing, ringers' walk and eight-sided stone lantern."""
from math import cos, sin, pi, tan
import numpy as np


DECK = 30.45


def crossing(c):
    def lay(part,x,z,y,w,d,h,role='crossing_lantern'):
        c.ashlar(role,(x,y+h/2,c.cross+z),(w,h,d),lucerna=part)

    for s in (-1,1):
        for t in (-1,1):
            lay('respond',s*c.n,t*4.08,.45,1.24,1.24,29.55)
        for x,z,w,a in [(s*c.n,0,8.16,pi/2),(0,s*4.08,2*c.n,0)]:
            c.window('crossing_lantern',x,.45,c.cross+z,w,20.55,.84,a,glazed=False)
            c.arch('vault_rib',x,.45,c.cross+z,w-.56,20.25,1.03,.32,a)
        lay('cheek',s*c.n,0,21,.84,8.16,9)
        for k in range(4):
            lay('corbel',s*(4.77-.14*k),0,28+k*.5,.84+.28*k,8.16,.5)
        lay('face',0,s*4.08,21,2*c.n,.84,9)
        # Four strips leave a true square light well through the ringing floor.
        lay('walk',0,s*3.25,30,4,2.5,.45,'floor')
        lay('return',s*3.8,0,30,3.6,9,.45,'floor')
        lay('rail',0,s*2.09,DECK,4,.18,.91,'sill')
        lay('rail',s*2.09,0,DECK,.18,4.36,.91,'sill')
        for x,z,a in [(s*4.08,0,pi/2),(0,s*4.08,0)]:
            for j in (-1,0,1):
                c.window('clerestory_frame',x+j*2.72*cos(a),DECK,c.cross+z-j*2.72*sin(a),
                         2.72,4,.62,a,glazed=not (x>0 and j==0))
            c.window('crossing_lantern',x,34.45,c.cross+z,3.38,2.6,.62,a,glazed=False)
            for t in (-1,1):
                c.plate('crossing_lantern',[(t*1.69,0),(t*4.08,0),(t*4.08,2.6),(t*1.69,2.6)],
                        .62,x,34.45,c.cross+z,a)

    # Ten stone flights socketed into the spine and outer cheeks. Landings
    # span the whole stair well; odd flights return to the crossing.
    for z in (0,1.6,3.2):
        lay('string',9.2,z,.45,4.8,.24,30)
    for j in range(10):
        y = .45+3*j
        for i in range(16):
            x = 6.95+.3*i if j%2==0 else 11.45-.3*i
            top = y+.1875*(i+1)
            lay(('rise',16*j+i),x,2.4 if j%2==0 else .8,top-.42,.3,1.6,.42,'approach_step')
        lay(('landing',j),6.2 if j%2 else 12.2,1.6,y+2.55,1.2,3.2,.45,'floor')
    lay('newel',13,1.6,.45,.4,3.4,21.3)
    for s in (-1,1):
        lay('tie',4.785,s*4.08,DECK,.79,.6,3.3)
        for j in range(3):
            c.window('clerestory_frame',6.52+2.68*j,21.75,c.cross+s*4.08,2.68,12,.6,lights=2)
    lay('end',13.2,0,21.75,.72,8.16,12)
    lay('cap',8.93,0,33.75,9.24,9,.48,'tower_cornice')

    def needle(x,y,z,width,height):
        for k in range(12):
            size = width*(13-k)/13
            c.profiled_prism('pinnacle',x,y+k*height/12,z,size,size,height/12,
                             profile=((0,1),(1,(12-k)/(13-k))))

    radius = 4.08
    half = radius*tan(pi/8)
    for i in range(8):
        a = i*pi/4
        x,z = radius*sin(a),c.cross+radius*cos(a)
        if i%2:
            # Diagonal relieving arch: seventeen voussoirs with one central key.
            def arc(k,r):
                return r*cos(k*pi/17),r*sin(k*pi/17)
            for k in range(17):
                poly = [arc(k,half),arc(k+1,half),arc(k+1,half-.39),arc(k,half-.39)]
                c.profile('vault_rib',poly,.74,x,34.45,z,a,squinch=(i,k))
            for s in (-1,1):
                pts = [(s*half*cos(t),half*sin(t)) for t in np.linspace(0,pi/2,12)]
                c.plate('wall_spandrel',pts+[(s*half,half)],.74,x,34.45,z,a)
            c.plate('crossing_lantern',[(-half,half),(half,half),(half,2.6),(-half,2.6)],.74,x,34.45,z,a)
        for y,h in [(37.05,.5),(44.55,.5),(48.55,.5)]:
            c.plate('tower_cornice',[(-half-.16,0),(half+.16,0),(half+.16,h),(-half-.16,h)],.9,x,y,z,a)
        c.window('clerestory_frame',x,37.55,z,2*half,7,.55,a,lights=3)
        c.window('crossing_lantern',x,45.05,z,2*half,3.5,.53,a,glazed=False)
        def vertex(r,y,s):
            return [r*sin(a+s*pi/8),y,c.cross+r*cos(a+s*pi/8)]
        p,_,q = vertex(4.43,0,1)
        c.stack_member('pier_shaft',p,37.05,q,.54,.54,12,'CYLINDER')
        needle(p,49.05,q,.94,4.8)
        c.slate_facet('nave_roof',vertex(.24,58,-1),vertex(.24,58,1),
                      vertex(4.93,49.05,-1),vertex(4.93,49.05,1),.14,i)
    needle(0,57.85,c.cross,.65,2.6)


def faults(boxes, cross):
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[0,0,cross]
    # Restrict repeated clearance tests to the occupied three-metre band.
    bands = {}
    def walk(x,z,y,dx=.32,dz=.32):
        band = int(y)
        if band not in bands:
            near = (hi[:,1]>=band-.001) & (lo[:,1]<band+3) & (lo[:,2]<10) & (hi[:,2]>-10)
            bands[band] = lo[near],hi[near]
        low,high = bands[band]
        if ((low<[x+dx,y+2,z+dz]) & (high>[x-dx,y+.001,z-dz])).all(1).any():
            yield 'blocked',x,z,y
        if not ((abs(high[:,1]-y)<1e-5) & (low[:,0]<=x+1e-5) & (high[:,0]>=x-1e-5)
                & (low[:,2]<=z+1e-5) & (high[:,2]>=z-1e-5)).any():
            yield 'missing',x,z,y
    for x in np.arange(-14,14,.25):
        yield from walk(x,-1,.45)
    for z in np.arange(-9,9,.25):
        yield from walk(0,z,.45)
    for z in np.arange(-1,2.5,.2):
        yield from walk(6.2,z,.45)
    for j in range(10):
        for i in range(16):
            x = 6.95+.3*i if j%2==0 else 11.45-.3*i
            yield from walk(x,2.4 if j%2==0 else .8,.45+3*j+.1875*(i+1),.14,.4)
        for z in np.linspace(.8,2.4,9):
            yield from walk(6.2 if j%2 else 12.2,z,3.45+3*j)
    for x in np.arange(2.9,6.3,.2):
        yield from walk(x,.6,DECK)
    for s in (-1,1):
        for t in np.linspace(-2.9,2.9,31):
            yield from walk(t,s*2.9,DECK)
            yield from walk(s*2.9,t,DECK)
    if ((lo<[1.95,48,1.95]) & (hi>[-1.95,.451,-1.95])).all(1).any():
        yield 'closed light well'
