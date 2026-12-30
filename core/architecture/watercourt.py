"""Court of Four Streams: recessed cruciform canal and paired honeycomb belvederes."""
import numpy as np
from .historic import hull
from .grammar import Bounds, paved_below


def origin(m):
    return -m.d/2-18-(36 if m.request.parameters.get('funduq') else 0)


def build_court(m):
    z, f = origin(m), m.y_f
    jade, gold = (32,132,134,255), (222,163,77,255)

    def lay(part,x,y,v,w,h,d,colour=None,role='wall'):
        start = len(m.placements)
        m.ashlar(role,(x,f+y+h/2,z+v),(w,h,d),part=part)
        if colour:
            for p in m.placements[start:]:
                p.material = colour
                p.substance = "glazed-tile" if colour == jade else "sandstone"

    def floor(x,v,w,d):
        lay('terrace',x,-f,v,w,f,d,role='paving')

    # Cut out the entire wet footprint rather than painting water on the flags.
    floor(0,16+m.T/2,2,4+m.T)
    floor(0,-19.5,12,11)
    lay('pool',0,-f,0,4,f-.08,4,jade,'paving')
    for s in (-1,1):
        floor(0,s*12,32,4)
        floor(s*13,0,6,20)
        lay('rill',0,-f,s*6,.8,f-.08,8,jade,'paving')
        lay('rill',s*6,-f,0,8,f-.08,.8,jade,'paving')
        lay('bridge',s*3.5,-.05,0,1.8,.05,.8,gold,'paving')
        for t in (-1,1):
            floor(s*5.2,t*6,9.6,8)
            floor(s*6,t*1.2,8,1.6)
        if s == 1 and any(m.request.parameters.get(k) for k in ('noria','dyeworks','mirage','azud','harir','aljibe','waraq','sikka', 'rukham','rasad','xativa','maydan','zayt','kitab','attar','mizan','qalam','fidda','saah','thalj')):
            for side in (-1, 1):
                lay('screen',15.6,0,side*7.8,.8,4,12.4)
            m.ring('door_arch','z',z,15.6,1.35,f+2.4,.25,'river.gate',.25,.8,'river')
        else:
            lay('screen',s*15.6,0,0,.8,4,28)
        lay('gate',s*9,0,13.6,13.2,4,.8)
        lay('return',s*10.6,0,-13.6,9.2,4,.8)
        lay('abutment',s*5.5,0,-19,1,5,10)
        lay("impost",s*4.8,4.6,-19,.4,.4,10,gold)
        for i in range(4):
            lay('spur',s*6.6,0,-15.25-2.5*i,1.2,5,.9)
        for i in range(5):
            lay('bench',s*4.5,0,-15-2*i,1,.54,2,gold)
        pavilion(m,s,z,f,lay,jade,gold)
    m.arch('door_arch','x',0,z+13.6,2.1,f+2.9,.3,'stream.gate',.8,.45)
    lay('back',0,0,-24.5,12,10,1)
    lay('dais',0,0,-23,6,.32,2,gold)
    lay('divan',0,.32,-23.5,4,.48,1,jade)
    for i in range(20):
        m.ring('gallery_arch','x',0,z-14.25-.5*i,4.6,f+5,.4,
               f'diwan.{i}',0,.5,'diwan')


def pavilion(m,s,z,f,lay,jade,gold):
    x = s*10
    for i in (-4.5,-1.5,1.5,4.5):
        for j in (-4.5,-1.5,1.5,4.5):
            if max(abs(i),abs(j)) == 4.5:
                lay('foot',x+i,0,j,.76,.36,.76,jade)
                lay('shaft',x+i,.36,j,.46,2.38,.46,role='gallery_post')
                lay('neck',x+i,2.74,j,.6,.26,.6,gold)
    for t in (-1,1):
        for i in (-3,0,3):
            for axis,a,b in [('x',x+i,z+t*4.5),('z',z+i,x+t*4.5)]:
                m.arch('gallery_arch',axis,a,b,1.27,f+3,.23,
                       f'kiosk.{s}.{axis}.{t}.{i}',.6,.32)
    # Inward corbel of square courses, each with a fringe of alternating drops.
    for k in range(7):
        r, y = 4.5-.6*k, 4.82+.43*k
        for t in (-1,1):
            lay('hood',x,y,t*r,2*r+.7,.43,.7,jade)
            lay('hood',x+t*r,y,0,.7,.43,2*r-.7,jade)
        n = 15-2*k
        for i in range(n):
            u = -.3*n+.6*i
            for dx,dz in ((u,r),(r,-u),(-u,-r),(-r,u)):
                # Flared upper bed projects inside the previous course.
                a,b = x+dx*.98,z+dz*.98
                if not k:
                    continue
                drop = .84 if i%2 else .48
                mesh = hull([(a+du*w,f+y-h,b+dv*w) for w,h in ((.29,0),(.055,drop))
                             for du in (-1,1) for dv in (-1,1)])
                m.mesh('capital',mesh,part='muqarnas',tier=k,side=s)
                m.placements[-1].material = gold if i%2 else (246,230,194,255)
    lay('seal',x,7.4,0,1.1,.43,1.1,gold)
    lay('crest',x,7.83,0,1.8,.35,1.8,jade)
    lay('knop',x,8.18,0,.55,.94,.55,gold)


def intact(placements):
    keys = {p.parameters.get('opening_id') for p in placements if p.parameters.get('keystone')}
    required = {'stream.gate', *(f'diwan.{i}' for i in range(20))}
    required.update(f'kiosk.{s}.{a}.{t}.{i}' for s in (-1,1) for a in 'xz'
                    for t in (-1,1) for i in (-3,0,3))
    return required <= keys and sum(p.parameters.get('part') == 'muqarnas' for p in placements) == 384


def faults(m, boxes):
    z = origin(m)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    lanes = [(-.7,.7,10,18+m.T),(-.7,.7,-22,-10)]
    for s in (-1,1):
        def cross(a,b,c,d):
            lanes.append((*sorted((s*a,s*b)),c,d))
        cross(2.85,4.15,-12,12)
        for v in (-11,11):
            cross(0,4,v-.7,v+.7)
        for v in (-3,3):
            cross(3,13,v-.6,v+.6)
        cross(12.4,13.6,-3,3)
    for a,b,c,d in lanes + [(-.4,.4,-10,10),(-10,10,-.4,.4),(-2,2,-2,2)]:
        wet = (a,b,c,d) not in lanes
        lane = Bounds((a,m.y_f+(-.08 if wet else 0),z+c),
                      (b,m.y_f+(-.05 if wet else 2.1),z+d))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane
