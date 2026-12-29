"""Les Degrés du Paradis — a split spring descending through three cloisters."""
from math import pi
from .hortus import site, arcade
from .stone_routes import blocked


COURTS = ((36,3),(60,6),(84,9))


def paradis(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),paradis=tag)

    def part(tag,u,t,y,w,d,h,color=(31,156,174)):
        c.add('cloister_floor' if color==(31,156,174) else 'bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),paradis=tag)
        c.placements[-1].material = (*color,255)

    bay = arcade(c,x,z,bed,'paradis')
    for t in range(3,30,6):
        bay(0,t,0)
        bed('deck',0,t,-.6,6,6,.6,floor)
        for s in (-1,1):
            c.arch('nave_arcade',x+s*2.6,c.b-12,z-t,6,11.4,.8,.62,pi/2,cusped=True)
            bed('bench',s*2.1,t,0,.56,4.8,.56,cap)
            for a in (-1,1):
                bed('leg',s*1.35,t+a*1.75,0,.58,.35,.9)
            bed('board',s*1.35,t,.9,.84,4.8,.14,cap)
            for i in range(6):
                v = t-2+.8*i
                part('trencher',s*1.47,v,1.04,.42,.48,.06,(161,76,38))
                part('cup',s*1.12,v,1.04,.16,.16,.28,(232,178,68))
            for a in (-1,1):
                c.window('clerestory_frame',x+s*2.92,c.b,z-t-a*1.3,2.6,5.6,.34,pi/2)

    # Each stair is flanked by a tailrace on the lower datum. Only the
    # cross-walks cap the water; elsewhere the open trench is 1.2 m wide.
    for t,y in COURTS:
        bed('plinth',0,t-3,-12,8,6,y+9)
        for i in range(15):
            bed('step',0,t-5.8+.4*i,y-3,8,.4,.2*(i+1),'approach_step')
        n = 36 if y==9 else 18
        bed('axis',0,t+n/2,-12,8,n,12+y,floor)
        for s in (-1,1):
            u = 4.6*s
            bed('bank',11.6*s,t+n/2,-12,12.8,n,12+y,floor)
            bed('bed',u,t+n/2,-12,1.2,n,11+y)
            bed('tail',u,t-3,-12,1.2,6,8+y)
            bed('wall',5.5*s,t-3,-12,.6,6,9+y)
            # Vertical curtain touches the upstream lip and downstream pool.
            part(('fall',s,y),u,t-.15,y-3.65,1.2,.3,3)
            for j in range(n//3):
                part(('reach',s,y,j),u,t+1.5+3*j,y-1,1.2,3,.35)
            for j in range(2):
                part(('tail',s,y,j),u,t-4.5+3*j,y-4,1.2,3,.35)
            for a in (3,15):
                bed('crossing',u,t+a,y-.34,1.2,4,.34,floor)
                for b in (9,15):
                    bay(s*b,t+a,y)
            bay(s*15,t+9,y)
            for v in (t+3,t+9,t+15):
                bed('rail',s*17.8,v,y,.4,6,.95,cap)
            for a in (-1,1):
                for b in (-1,1):
                    p,q = s*9+a*1.45,t+9+b*1.45
                    bed('parterre',p,q,y,2.6,2.6,.45,cap)
                    for i in range(5):
                        for j in range(5):
                            h = .28+.12*min(i,j,4-i,4-j)
                            part('hedge',p-1+i*.5,q-1+j*.5,y+.45,.49,.49,h,(51,112+8*i,73))
                            if (i+j)%2==0:
                                part('rose',p-1+i*.5,q-1+j*.5,y+.45+h,.26,.26,.2,
                                     (193,49,66) if a==b else (245,191,68))

    # An elevated wash trough spills through two grated sockets into the races.
    bed('basin',0,111,9,8,2,.68,cap)
    for a in (-1,1):
        bed('lip',0,111+a*.86,9.68,8,.28,.54,cap)
        part(('spill',a),4.6*a,111,8.35,1.2,1.44,1.71)
        for j in range(6):
            part('grate',4.6*a,110.4+.24*j,10.06,1.2,.06,.08,(198,148,67))
        for j in range(2):
            part(('spring',a,j),a*(1+2*j),111,9.68,2,1.44,.38)
    for level in range(3):
        y = 9+8*level
        r = 8-level*1.5
        for s in (-1,1):
            for a in (-1,1):
                bed('pier',s*r,111+a*r,y,1.24,1.24,8)
                c.spire(x+s*r,c.b+y+8,z-111-a*r,1.34,5,'pinnacle')
            for rot in (0,1):
                def frame(offset):
                    return (s*r,111+offset) if rot else (offset,111+s*r)
                p,q = frame(0)
                bed('cornice',p,q,y+7.45,2.1 if rot else 2*r,2*r if rot else 2.1,.55,cap)
                for j in (-1,0,1):
                    p,q = frame(j*2*r/3)
                    c.arch('nave_arcade',x+p,c.b+y,z-q,2*r/3,7.45,.88,.44,rot*pi/2,cusped=True)
                if level<2:
                    p,q = frame(0)
                    bed('setback',p-s*.75*rot,q-s*.75*(1-rot),y+8,2.6 if rot else 2*r,
                        2*r if rot else 2.6,.38,cap)
    c.spire(x,c.b+33,z-111,11,22)


def routes():
    for i in range(75):
        yield 0,-.2-.4*i,0
    for t,y in COURTS:
        for i in range(15):
            yield 0,-t+5.8-.4*i,y-2.8+.2*i
        for i in range(45):
            yield 0,-t-.2-.4*i,y
        for a in (3,15):
            for i in range(-30,31):
                yield i/2,-t-a,y
        for s in (-1,1):
            for i in range(25):
                yield 15*s,-t-3-i/2,y
    for i in range(16):
        yield 0,-102.2-.4*i,9


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    yield from blocked(local,((u,v,y+12) for u,v,y in (routes() if samples is None else samples)))


def dry_joints(bounds):
    """Follow each outlet by contact and non-increasing free surface."""
    import numpy as np
    for s in (-1,1):
        path = [('spring',-s,0),('spring',s,0),('spring',s,1),('spill',s)]
        for _,y in reversed(COURTS):
            # The spring at station 111 straddles panels 8/9. Check the
            # backwater to the closed end independently of the downhill run.
            if y==9:
                path.extend(('reach',s,y,j) for j in (9,10,11,10,9))
            path.extend(('reach',s,y,j) for j in reversed(range(9 if y==9 else 6)))
            path.extend([('fall',s,y),('tail',s,y,1),('tail',s,y,0)])
        for a,b in zip(path,path[1:]):
            if a not in bounds or b not in bounds:
                yield a,b
                continue
            lo,hi = bounds[a]
            low,high = bounds[b]
            joint = np.minimum(hi,high)-np.maximum(lo,low)
            outlet = lo[1] if a[0] in ('spill','fall') else hi[1]
            if joint.min() < -1e-5 or (joint>.01).sum()<2 or abs(outlet-high[1])>1e-5:
                yield a,b
