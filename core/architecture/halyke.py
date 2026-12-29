"""Halyke: brine falls and salt market in the west precinct of a triconch."""
from collections import Counter
import numpy as np
from .sinai import station
from .stone_routes import blocked


BRINE = (49,154,166,255)
SALT = (250,241,221,255)


def halyke(c):
    z = c.z0-c.narthex-c.outer

    def lay(tag,x,v,w,d,a,b,role='pier',color=None):
        start = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),salt=tag)
        if color:
            for p in c.placements[start:]:
                p.material = color
                p.substance = 'glazed-tile'

    def terrace(tag,l,r,a,b,y):
        if y>.4:
            c.shell('platform',l,r,z+a,z+b,0,y-.4,.6,salt='retaining')
        c.slab('floor',l,r,z+a,z+b,y-.4,y,.9,salt=tag)

    terrace('market',-21,21,-16,0,.4)
    for i,x in enumerate((-8,0,8)):
        station(c,x,z-8,.4,i)
        # Stone weighing tables flanking a clear transverse aisle.
        for s in (-1,1):
            if x == 0 and s == 1:
                continue
            lay('bench',x,-8+s*2,3,1,.4,1.2,'platform')
            for k in range(5):
                for j in range(3-abs(k-2)):
                    lay('loaf',x+.52*(k-2),-8+s*2,.48,.7,1.2+j*.2,1.4+j*.2,'floor',SALT)

    # Ten one-metre weirs per terrace. The first feeds lateral headers.
    for j in range(3):
        v,y = -16-10*j,.4+2*j
        terrace(('bed',j),-21,21,v-10,v,y)
        for k in range(10):
            u,h = v-k-.5,y+.2*(k+1)
            lay(('sill',j,k),0,u,3,1,y,h,'platform')
            lay(('flow',j,k),0,u,2.2,1,h,h+.25,'floor',BRINE)
            for s in (-1,1):
                if k!=0:
                    lay('curb',1.3*s,u,.4,1,h,h+.6,'cornice')
                else:
                    lay('feed',8.75*s,u,14.5,1,y,h,'platform')
                    lay('header',8.55*s,u,14.9,1,h,h+.25,'floor',BRINE)
                    if not j:
                        lay('dam',8*s,v+.15,16,.3,y,y+.65)
                    else:
                        lay('dam',8.75*s,v+.15,14.5,.3,y-2,y+.65)
                top = y+.2*(k+1)
                lay(('rise',s,j,k),s*18,v-6.2-.4*k,3,.4,y,top,'floor')
        for s in (-1,1):
            # Two pans on each branch, separated by a harvesting causeway.
            for i in range(2):
                x = s*(5.25+7*i)
                lay(('pan',s,j,i),x,v-5,6.5,8,y,y+.38,'floor',
                    [(206,146,127,255),(115,188,177,255),BRINE][j])
                for k in range(6):
                    for l in range(4):
                        lay('crust',x+k-2.5,v-8.45+l,.91,.85,y+.38,y+.42+.03*((k+l)%4),'floor',SALT)
            for x in (1.75,8.75,15.75):
                lay('divider',s*x,v-5,.5,8,y,y+.65)
            lay('back',8.75*s,v-9.25,14.5,.5,y,y+.65)
            lay('wall',20.5*s,v-5,1,10,y,y+2)
            for k in range(5):
                lay('merlon',20.5*s,v-1-2*k,1,1,y+2,y+3)
    terrace('landing',-21,21,-53,-46,6.4)
    # Seven keyed spans carry a seawater leat beside the battlement walk.
    for i in range(7):
        x = (i-3)*6
        for s in (-1,1):
            lay('pier',x+s*2.7,-48, .6,4,6.4,11)
        for lane in range(4):
            c.arch('window_arch','x',x,z-49.5+lane,2.4,11,.6,f'halyke.{i}.{lane}',1)
        lay(('deck',i),x,-48,6,4,14,14.4,'floor')
        lay('lip',x,-47.8,6,.4,14.4,15.4)
        lay('parapet',x,-49.8,6,.4,14.4,15.5)
        lay('leat',x,-47,6,1.2,14.4,14.95,'floor',BRINE)
        if i!=3:
            lay('lip',x,-46.2,6,.4,14.4,15.4)
        else:
            for s in (-1,1):
                lay('lip',2*s,-46.2,2,.4,14.4,15.4)
        for k in range(3):
            lay('merlon',x-2+2*k,-49.8,1,.4,15.5,16.4)
    lay('spout',0,-46.2,2,.4,14.4,14.95,'floor',BRINE)
    lay('fall',0,-45.85,2,.3,6.65,14.95,'floor',BRINE)
    for s in (-1,1):
        x = 24*s
        terrace('tower',x-3,x+3,-51,-45,14.4)
        for t in (-1,1):
            lay('guard',x,-48+t*2.65,6,.7,14.4,17)
            for k in range(3):
                lay('tooth',x-2+k*2,-48+t*2.65,1,.7,17,18)
        # A straight stair on the outer curtain reaches each guardroom.
        terrace('apron',min(21*s,30*s),max(21*s,30*s),-17,-5,.4)
        terrace('return',min(27*s,30*s),max(27*s,30*s),-51,-45,14.4)
        for k in range(70):
            v,h = -17.2-.4*k,.6+.2*k
            lay(('watch',s,k),28.5*s,v,3,.4,max(0,h-.5),h,'floor')
            for t in (-1,1):
                lay('string',28.5*s+t*1.1,v,.8,.4,0,h-.5)
                lay('rail',28.5*s+t*1.3,v,.4,.4,h,h+1)
        lay('shield',s*29.7,-48,.6,6,14.4,17)


def intact(parts):
    tags = Counter()
    keys = set()
    for p in parts:
        d = p.parameters
        tags[d.get('salt')] += 1
        if d.get('sinai')=='cap':
            tags['cap',d['station']] += 1
        if d.get('keystone') and str(d.get('opening_id')).startswith(('halyke.','sinai.')):
            keys.add(d['opening_id'])
    return (len(keys)==40 and tags['fall'] and tags['spout'] and
            all(tags['watch',s,k] for s in (-1,1) for k in range(70)) and
            all(tags['deck',i] for i in range(7)) and
            all(tags['cap',j]==288 and all(tags[t,j,k] for t in ('flow','sill') for k in range(10))
                and all(tags['pan',s,j,i] for s in (-1,1) for i in range(2))
                and all(tags['rise',s,j,k] for s in (-1,1) for k in range(10)) for j in range(3)))


def route():
    for v in np.arange(-.2,-8,-.25):
        yield 0,v,.4
    for s in (-1,1):
        for x in np.arange(0,18,.25):
            yield x*s,-8,.4
        for x in np.arange(18,28.5,.25):
            yield s*x,-8,.4
        for v in np.arange(-8,-17,-.25):
            yield s*28.5,v,.4
        for k in range(70):
            yield s*28.5,-17.2-.4*k,.6+.2*k
        for v in np.arange(-45,-49,-.25):
            yield s*28.5,v,14.4
        for v in np.arange(-8,-16,-.25):
            yield 18*s,v,.4
        for j in range(3):
            for k in range(24):
                yield 18*s,-16-10*j-k*.25,.4+2*j
            for k in range(10):
                yield 18*s,-22.2-10*j-k*.4,.6+2*j+.2*k
        for v in np.arange(-46,-52,-.25):
            yield 18*s,v,6.4
    for x in np.arange(-18,18,.25):
        yield x,-51,6.4
    for x in np.arange(-28.5,28.6,.25):
        yield x,-48.8,14.4


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())
