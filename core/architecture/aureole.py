"""Aureole: cathedral treasury. Public ostension above a dogleg custodial route."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .galilee import WEST, barrel
from .ribvault import web_courses

X = 20


def treasury(c):
    z = c.cross
    def lay(part,u,v,y,w,d,h,role='transept'):
        c.ashlar(role,(X+u,c.b+y+h/2,z+v),(w,h,d),treasury=part)

    def gate(u,v,width,depth,top):
        c.window('west_portal',X+u,c.b,z+v,width,4,depth,pi/2,glazed=False)
        lay('lintel',u,v,4,depth,width,top-4)

    edge = c.w*.51-X
    lay('court',(edge+36)/2,0,-c.b,36-edge,16,c.b,'foundation')
    arc = pointed_arc(6,6,16)
    spring = c.b+9
    for u in (0,12,24):
        c.rib('vault_rib',[(X+u,spring+b,z+a) for a,b in arc],.23)
        if u!=12:
            for half in (arc[:17],arc[16:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,X+u,spring,z,pi/2)
            continue
        for center in (6,18):
            profile = [(1+a/6,spring+b) for a,b in arc[:17]]
            for course,m in web_courses(profile,6,z-6,z+6,.22):
                m.apply_translation((X+center,0,0))
                c.mesh('vault_web',m,construction='ashlar stack',unit='web',
                       treasury=('cell',center),course=course)
            for s in (-1,1):
                c.rib('vault_rib',[(X+center+a,spring+b,z+s*a) for a,b in arc],.21)
            lay('boss',center,0,14.42,.9,.9,.68,'vault_boss')

    for v,w in [(-4.5,3),(0,6),(4.5,3)]:
        gate(-.3,v,w,.6,4.6)
        c.window('clerestory_frame',X-.3,c.b+4.6,z+v,w,4.4,.6,pi/2)
    for s in (-1,1):
        for u in range(0,25,6):
            for k in range(3):
                d = 1.5-.48*k
                lay('spur',u,s*(6.6+d/2),3*k,1,d,3,'porch_spur')
            c.profiled_prism('pinnacle',X+u,spring,z+s*6.85,.54,.54,4)
            if u==24:
                continue
            lay('dado',u+3,s*6.3,0,6,.6,5.3)
            c.window('clerestory_frame',X+u+3,c.b+5.3,z+s*6.3,6,3.7,.6,lights=3)
            if u>=6:
                width = 4.5 if u==6 else 6
                c.window('nave_arcade',X+u+6-width/2,c.b,z+s*3,width,4.1,.6,glazed=False)
        for u in (6,18):
            for half in (arc[:17],arc[16:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,X+u,spring,z+s*6.3)
            c.rib('vault_rib',[(X+u+a,spring+b,z+s*6) for a,b in arc],.2)
        # Short first arch meets the landing at the head of the stair.
        for i in range(25):
            h = .18*(i+1)
            u = .15+.3*i
            lay(('rise',s,i),u,s*4.5,0,.3,3,h,'approach_step')
            lay('guard',u,s*3.12,h,.3,.24,.96,'sill')
        lay(('balcony',s),15.75,s*4.5,4.1,16.5,3,.4,'floor')
        lay('rail',15.75,s*3.12,4.5,16.5,.24,.92,'sill')
        for j in range(8):
            u = 8.5+2*j
            lay(('plinth',s,j),u,s*5.47,4.5,1.2,.86,1,'cloister_pier')
            lay('casket',u,s*5.47,5.5,1,.6,.48,'pier_capital')
            c.plate('ridge',[(-.59,0),(.59,0),(0,.52)],.7,X+u,c.b+5.98,z+s*5.47)
            c.foil('rose_tracery',X+u,c.b+5.74,z+s*5.15,.18,radius=.035)
    # Offset inner opening forces a turn in the continuous sentry passage.
    gate(24.5,0,3,1,9)
    gate(27.4,1.5,3,.8,5)
    lay('inner',27.4,-1.5,0,.8,3,5)
    lay('inner',32.6,0,0,.8,6,5)
    lay('outer',35.5,0,0,1,12,9)
    for s in (-1,1):
        lay('outer',24.5,s*3.75,0,1,4.5,9)
        lay('outer',30,s*5.5,0,10,1,9)
        lay('inner',30,s*2.6,0,4.4,.8,5)
        for j in range(8):
            lay('merlon',24.75+1.5*j,s*5.5,9.4,.84,1,1.2)
    barrel(c,X+30,z-WEST-3,6,c.b+5,3,3.6,True)
    arch = pointed_arc(2.5,3.1,11)
    for s in (-1,1):
        for half in (arch[:12],arch[11:]):
            c.plate('wall_spandrel',np.vstack((half,[0,0])),.5,X+30,c.b+5,z+s*2.55)
        for k in range(3):
            d = .25*(k+1)
            lay('corbel',30,s*(5-d/2),7.8+.4*k,10,d,.4)
            lay('corbel',30+s*(5-d/2),0,7.8+.4*k,d,10-2*d,.4)
    lay('cope',30,0,8.6,6,6,.4)
    lay('watch',30,0,9,12,12,.4,'floor')
    lay('coffer',30.5,-.8,0,2,1.25,1.1,'pier_capital')


def faults(boxes,cross):
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[X,.45,cross]
    def check(x,z,h=0):
        if ((lo<[x+.13,h+2,z+.36]) & (hi>[x-.13,h+.001,z-.36])).all(1).any():
            yield 'blocked',x,z
        if not ((abs(hi[:,1]-h)<1e-5) & (lo[:,0]<=x+1e-5) & (hi[:,0]>=x-1e-5)
                & (lo[:,2]<=z+1e-5) & (hi[:,2]>=z-1e-5)).any():
            yield 'unsupported',x,z
    for x in np.arange(-4,26.1,.25):
        yield from check(x,0)
    for x in np.arange(26,31.6,.25):
        yield from check(x,1.5)
    for s in (-1,1):
        for v in np.arange(0,4.51,.25):
            yield from check(-2,s*v)
            if v<=4:
                for x in (26,34):
                    yield from check(x,s*v)
        for x in np.arange(26,34,.25):
            yield from check(x,s*4)
        for x in np.arange(-2,0,.25):
            yield from check(x,s*4.5)
        for i in range(25):
            yield from check(.15+.3*i,s*4.5,.18*(i+1))
        for x in np.arange(7.65,23.8,.25):
            yield from check(x,s*4.35,4.5)
