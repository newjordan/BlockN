"""Albolafia: river lift and two-storey acequia at the east gate of Four Streams."""
from collections import Counter
from math import cos, sin, tau, pi
import numpy as np
from .grammar import Bounds, paved_below
from .historic import hull
from .watercourt import origin

RISE = 6.48
JADE = (30, 139, 143, 255)
OCHRE = (201, 119, 57, 255)


def build_noria(m):
    z, f = origin(m), m.y_f

    def bed(part, x, y, v, w, h, d, colour=None):
        start = len(m.placements)
        m.ashlar('wall', (x, f+y+h/2, z+v), (w,h,d), part=part)
        if colour:
            for p in m.placements[start:]:
                p.material = colour
                p.substance = 'glazed-tile' if colour == JADE else 'sandstone'

    # A six-bay open loggia on each flank carries a continuous striped barrel.
    bed('quay',28,-.4,0,24,.4,6)
    for level, y in enumerate((0,5.4)):
        for s in (-1,1):
            for i in range(7):
                x = 16.5+i*23/6
                bed('respond',x,y,s*2.5,1,2,1)
                bed('abacus',x,y+2,s*2.5,1.1,.2,1.1,OCHRE)
                if i:
                    m.ring('gallery_arch','x',x-23/12,z+s*2.5,1.45,f+y+2.2,.32,
                           f'river.{level}.{s}.{i}',.28,1,'river')
                if level:
                    bed('merlon',x,11.32,s*2.5,1,.58,1)
            bed('spring',28,y+4.25,s*2.65,24,.75,.7)
        # Transverse rings spring at the impost; longitudinal arches fill the haunch.
        for i in range(48):
            for k in range(17):
                a,b = k*pi/17,(k+1)*pi/17
                profile = [(r*cos(t),f+y+4.25+h*sin(t)) for r,h,angles in
                           ((2.3,.75,(a,b)),(2,.45,(b,a))) for t in angles]
                m.mesh('gallery_arch',m.plate(profile,.5,'z',z,16.25+i*.5),
                       opening_id=f'acequia.{level}.{i}',course=k,keystone=k==8)
                if k%2:
                    m.placements[-1].material = (239,222,189,255)
                    m.placements[-1].substance = 'limestone'
        bed('deck',28,y+5,0,24,.4,6)
    for s in (-1,1):
        bed('parapet',28,10.8,s*2.5,24,.52,1)
        for i in range(6):
            x = 16.5+(i+.5)*23/6
            bed('battlement',x,11.32,s*2.5,1,.58,1)
    # Stair outside the north arcade. Return through the fourth bay.
    bed('apron',17.6,-.4,-4,3.2,.4,2)
    for i in range(30):
        bed('ascent',19.36+.32*i,-.4,-4,.32,.4+.18*(i+1),2)
    bed('landing',30,-.4,-4,2.4,5.8,2)
    # Glazed channel continues over a separate line of piers beside the rotor.
    for x in (40.5,44,47.5):
        bed('aqueduct',x,1.05 if x==47.5 else -6.4,1.7,1,2.95 if x==47.5 else 10.4,1.2)
    for x in (42.25,45.75):
        m.ring('gallery_arch','x',x,z+1.7,1.25,f+2.4,.35,f'carrier.{x}',0,1.2,'river')
    bed('carrier',44,4,1.7,8,1.4,1.2)
    bed('acequia',32,5.4,1.55,32,.16,.8,JADE)
    for v in (1.05,2.05):
        if v == 2.05 and (m.request.parameters.get('dyeworks') or m.request.parameters.get('mirage') or m.request.parameters.get('azud') or m.request.parameters.get('harir') or m.request.parameters.get('aljibe') or m.request.parameters.get('waraq') or m.request.parameters.get('sikka') or m.request.parameters.get('rukham') or m.request.parameters.get('rasad') or m.request.parameters.get('xativa') or m.request.parameters.get('maydan') or m.request.parameters.get('zayt') or m.request.parameters.get('kitab') or m.request.parameters.get('attar') or m.request.parameters.get('mizan') or m.request.parameters.get('qalam') or m.request.parameters.get('fidda') or m.request.parameters.get('thalj') or m.request.parameters.get('saah')):
            from .dyeworks import X
            for a,b in [(16,X-.4),(X+.4,48)]:
                bed('lip',(a+b)/2,5.4,v,b-a,.5,.2,OCHRE)
        else:
            bed('lip',32,5.4,v,32,.5,.2,OCHRE)
    bed('stop',47.9,5.56,1.55,.2,.34,.8)
    bed('sluice',15.8,4,1.55,.4,1.4,1.2)
    # River bed and independent masonry axle bearings.
    bed('race',47,-6.6,0,20,1.3,10,JADE)
    for s in (-1,1):
        bed('bearing',47,-6.4,s*1.65,1.5,6.4,1.2)
        if s==1:
            bed('cap',47.6,.36,1.7,.55,.69,1.2)
        bed('saddle',47,0,s*1.65,1.7,.36,1.35,OCHRE)
    wheel(m, z, f+.65)
    # Bring the river bed to world zero; carry the raised precinct on retaining walls.
    for s in (-1,1):
        bed('revetment',s*(m.w/2-.5),-6.6,-z,1,6.48,m.d)
        bed('revetment',0,-6.6,-z+s*(m.d/2-.5),m.w-2,6.48,1)
        bed('revetment',s*15.5,-6.6,0,1,6.48,28)
        bed('revetment',0,-6.6,s*13.5,30,6.48,1)
        bed('revetment',s*5.5,-6.6,-19.5,1,6.48,11)
        bed('quay_wall',28,-6.6,s*2.5,24,6.2,1)
    bed('revetment',0,-6.6,-24.5,10,6.48,1)
    bed('quay_wall',39.5,-6.6,0,1,6.2,4)
    bed('quay_wall',23.4,-6.6,-4.5,14.8,6.2,1)
    for p in m.placements:
        x,y,v = p.position
        p.position = (x,y+RISE,v)


def wheel(m, z, y):
    """Twin polygonal rims. Each scoop has a back and two cheeks, open to the trough."""
    for i in range(32):
        a = tau*i/32
        def piece(part, r0, r1, t0, t1, v0, v1, colour, substance='wrought-iron'):
            mesh = hull([(47+r*cos(a)-t*sin(a), y+r*sin(a)+t*cos(a), z+v)
                         for r in (r0,r1) for t in (t0,t1) for v in (v0,v1)])
            m.mesh('finial',mesh,part=part,station=i)
            p = m.placements[-1]
            p.material, p.substance = colour, substance
        iron = (71,59,50,255)
        for v in (-.56,.56):
            piece('rim',5.25,5.55,-.55,.55,v-.08,v+.08,iron)
            if not i%2:
                piece('spoke',.35,5.3,-.1,.1,v-.08,v+.08,OCHRE,'wrought-iron')
        piece('paddle',5.5,6.35,-.38,-.29,-.68,.84,iron)
        piece('scoop',5.55,5.65,-.29,.38,-.52,.91,JADE,'glazed-tile')
        piece('cheek',5.65,6.22,.29,.38,-.52,.91,OCHRE,'fired-clay-brick')
        piece('backplate',5.65,6.22,-.29,.29,-.6,-.52,OCHRE,'fired-clay-brick')
    for part,r,d in [('axle',.29,5),('hub',.68,1.6)]:
        profile = [(r*cos(i*pi/12),y+r*sin(i*pi/12)) for i in range(24)]
        m.mesh('finial',m.plate(profile,d,'x',47,z),part=part)


def intact(placements):
    keys = {p.parameters.get('opening_id') for p in placements if p.parameters.get('keystone')}
    required = {'river.gate','carrier.42.25','carrier.45.75'}
    for level in range(2):
        required.update(f'river.{level}.{s}.{i}' for s in (-1,1) for i in range(1,7))
        required.update(f'acequia.{level}.{i}' for i in range(48))
    parts = [(p.parameters.get('part'),p.parameters.get('station')) for p in placements]
    counts = Counter(parts)
    return (required <= keys and counts['axle',None] == counts['hub',None] == 1 and
            all(counts['rim',i]==2 and counts['spoke',i]==(0 if i%2 else 2) and
                all(counts[tag,i]==1 for tag in ('paddle','scoop','cheek','backplate'))
                for i in range(32)))


def faults(m, boxes):
    z = origin(m)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    lanes = [(13,39.9,0,-.55,.55),(17.6,18.8,0,-4.5,0),
             (18,19.2,0,-4.5,-3.5),(28.8,30.5,5.4,-4.5,-3.5),
             (29.4,30.5,5.4,-4,0),(16.1,39.9,5.4,-.55,.55),
             (16,47.8,5.56,1.16,1.94)]
    lanes.extend((19.2+.32*i,19.52+.32*i,.18*(i+1),-4.5,-3.5) for i in range(30))
    for a,b,y,c,d in lanes:
        floor = m.y_f+y
        lane = Bounds((a,floor,z+c),(b,floor+(.3 if y==5.56 else 2.1),z+d))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane
