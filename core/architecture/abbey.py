"""Perpendicular refectory range off the middle bay of the west walk."""
from math import pi

import numpy as np
from core.architectural_geometry import extrude_profile


def entrance(c):
    start = c.front + .2*c.w
    pitch = (c.cross-c.cross_width/2-start)/c.bays
    return 1.2*c.outer+.05*c.w+8, start+((c.bays-1)//2+.5)*pitch-8.5


def clear_aisle(c, boxes):
    x,z = entrance(c)
    lo = [x-.64,c.b+.01,z-16+1e-5]
    hi = [x+.64,c.b+2.12,z+2.5]
    bounds = np.asarray(boxes)
    return not np.any(((bounds[:,0]<hi) & (bounds[:,1]>lo)).all(axis=1))


def refectory(c, x, z):
    def stone(part, u, bottom, station, width, height, depth, role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+bottom+height/2,z-station),(width,height,depth),register=part)

    stone('pavement',0,-c.b,9.6,7.2,c.b,19.2,'cloister_floor')
    spring = c.b+5
    c.arch('cloister_portal',x,c.b,z-.3,2.6,4.2,.6,.24)
    c.portal_infill(x,z-.3,2.6,4.2,3.6,spring,depth=.6)
    if c.kitchen or c.lavatorium or c.charnel or c.vinea or c.hortus or c.granarium or c.maree or c.aumone or c.librairie or c.paradis or c.asile or c.melisse or c.ecluse:
        c.arch('cloister_portal',x,c.b,z-18.9,2.6,4,.6,.24)
        c.portal_infill(x,z-18.9,2.6,4,2,spring,depth=.6)
        if c.ecluse:
            from .ecluse import ecluse
            ecluse(c)
        elif c.melisse:
            from .melisse import melisse
            melisse(c)
        elif c.asile:
            from .asile import asile
            asile(c)
        elif c.paradis:
            from .paradis import paradis
            paradis(c)
        elif c.librairie:
            from .librairie import librairie
            librairie(c)
        elif c.aumone:
            from .aumone import aumone
            aumone(c)
        elif c.maree:
            from .maree import maree
            maree(c)
        elif c.granarium:
            from .granarium import granarium
            granarium(c)
            if c.froment:
                from .froment import froment
                froment(c)
        elif c.hortus:
            from .hortus import hortus
            hortus(c)
        elif c.vinea:
            from .vinea import vinea
            vinea(c)
            if c.vendange:
                from .vendange import vendange
                vendange(c)
        elif c.charnel:
            from .charnel import requiem
            requiem(c)
        elif c.lavatorium:
            from .lavatorium import fountain
            fountain(c)
        else:
            from .kitchen import cookhouse
            cookhouse(c)
    else:
        c.window('clerestory_frame',x,c.b+1.2,z-18.9,4,3.8,.6,lights=3)
        stone('end',0,0,18.9,4,1.2,.6)
    for s in (-1,1):
        stone('end',s*2.8,0,18.9,1.6,5,.6)
        for j in range(6):
            v = 2.1+3*j
            c.window('clerestory_frame',x+s*3.3,c.b+1.5,z-v,1.8,3.1,.6,pi/2)
            stone('dado',s*3.3,0,v,.6,1.5,3)
            for k in (-1,1):
                stone('respond',s*3.3,1.5,v+k*1.2,.6,3.1,.6)
            stone('impost',s*3.3,4.6,v,.6,.4,3)
        for j in range(7):
            for i in range(3):
                reach = 1.2-.32*i
                stone('buttress',s*(3.6+reach/2),i*1.6,.6+j*3,reach,1.6,.64,'cloister_spur')

    _barrel(c,x,z,spring,'frater')

    def table(u, base, v, w, d, part):
        for sign in (-1,1):
            if w > d:
                stone(part,u+sign*w*.36,base,v,.22,.7,d*.8)
            else:
                stone(part,u,base,v+sign*d*.36,w*.8,.7,.22)
        stone(part,u,base+.7,v,w,.12,d)

    if c.kitchen or c.lavatorium or c.charnel or c.vinea or c.hortus or c.granarium or c.maree or c.aumone or c.librairie or c.paradis or c.asile or c.melisse or c.ecluse:
        for sign in (-1,1):
            table(sign*2,0,17.25,1.7,.8,'high_table')
    else:
        stone('dais',0,0,17.5,6,.36,2.2)
        stone('step',0,0,16.2,6,.18,.4)
        table(0,.36,17.25,4.6,.8,'high_table')
    for s in (-1,1):
        for v in (3.5,6.5,9.5,12.5):
            if s==1 and v in (6.5,9.5):
                continue
            table(s*1.6,0,v,.8,2.9,'board')
            stone('bench',s*2.55,0,v,.4,.45,2.9)
    for i in range(6):
        stone('pulpit_stair',2.4,0,5.65+.3*i,1.2,.18*(i+1),.3)
    stone('pulpit',2.25,0,8.35,1.5,1.08,2.1)
    for i in range(5):
        stone('baluster',1.62,1.08,7.5+i*.42,.18,.84,.18)
    stone('lectern',1.62,1.92,8.35,.54,.14,2.1)


def _barrel(c,x,z,spring,register):
    from .cathedral import pointed_arc

    # Vault and weather skin share the same radial beds. Bridge the apex
    # with one saddle key instead of leaving a longitudinal ridge joint.
    inner,outer,skin = [pointed_arc(r,h,16) for r,h in [(3,3.8),(3.6,4.4),(3.69,4.49)]]
    for v in (.3,18.9):
        for half in (inner[:17],inner[16:]):
            c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x,spring,z-v)
    for i in range(32):
        if i==16:
            continue
        end = 18 if i==15 else i+2
        for role,a,b in [('cloister_rib',inner,outer),('chapter_slate',outer,skin)]:
            profile = np.vstack((a[i:end],b[i:end][::-1]))
            for ring in range(32):
                mesh = extrude_profile(profile,.6)
                mesh.apply_translation((x,spring,z-.3-.6*ring))
                c.mesh(role,mesh,register=register,ring=ring,unit='key' if i==15 else 'wedge',
                       construction='ashlar stack',course=i)


def dormitory(c, x, z):
    """Parallel dorter above the writing room, reached across the corner court."""
    def stone(part,u,y,v,w,h,d,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-v),(w,h,d),register=part)

    stone('court',1.25,-c.b,-1.5,4.7,c.b,3,'cloister_floor')
    stone('scriptorium',0,-c.b,9.6,7.2,c.b,19.2,'cloister_floor')
    c.arch('cloister_portal',x,c.b,z-.3,2.6,3.8,.6,.23)
    c.portal_infill(x,z-.3,2.6,3.8,3.6,c.b+4.32,depth=.6)
    for v,y in [(.3,4.32),(18.9,0),(18.9,4.32)]:
        if v==18.9 and ((c.waterworks and y) or (c.papier and not y)):
            c.arch('cloister_portal',x,c.b+y,z-v,2.6,3.8,.6,.23)
            for side in (-1,1):
                stone('jamb',side*2.45,y,v,2.3,4.32,.6)
            stone('lintel',0,y+3.8,v,2.6,.52,.6)
            continue
        c.window('clerestory_frame',x,c.b+y+1,z-v,3,3,.6,lights=3)
        stone('sill',0,y,v,3,1,.6)
        for side in (-1,1):
            stone('jamb',side*2.55,y,v,2.1,4,.6)
        stone('band',0,y+4,v,7.2,.32,.6)
    for side in (-1,1):
        for j in range(6):
            v = 2.1+3*j
            for y in (0,4.32):
                if c.matins and side==1 and j==4 and y:
                    c.arch("cloister_portal",x+3.3,c.b+y,z-v,2.4,3.6,.6,.2,pi/2)
                    for k in (-1,1):
                        stone("jamb",3.3,y,v+k*1.35,.6,4.32,.3)
                    stone("lintel",3.3,y+3.6,v,.6,.72,2.4)
                    continue
                c.window('clerestory_frame',x+side*3.3,c.b+y+1.1,z-v,1.8,2.9,.6,pi/2)
                stone('sill',side*3.3,y,v,.6,1.1,3)
                for k in (-1,1):
                    stone('jamb',side*3.3,y+1.1,v+1.2*k,.6,2.9,.6)
                stone('band',side*3.3,y+4,v,.6,.32,3,'cloister_spur')
            if side<0 or j>=4:
                if not (c.matins and side==1 and j==4):
                    stone('cot',side*1.86,4.32,v,2.16,.38,.94)
                    stone('bolster',side*2.66,4.7,v,.4,.18,.86,'cloister_spur')
                for k in (-1,1):
                    stone('desk_leg',side*2.32,0,v+.58*k,.82,.76,.18)
                stone('desk',side*2.32,.76,v,1,.12,1.6,'cloister_spur')
                stone('seat',side*1.47,0,v,.42,.44,.5)
        for j in range(7):
            for i in range(4):
                run = 1.1-i*.22
                stone('spur',side*(3.6+run/2),2.16*i,.6+j*3,run,2.16,.64,'cloister_spur')

    # Spine arcade stops short of the vestibule. A longitudinal sleeper
    # over the entrance carries the first strip of flagging.
    for j in range(5):
        v = 5.1+j*3
        c.arch('cloister_portal',x,c.b,z-v,2.3,3.56,.5,.2,pi/2)
        c.portal_infill(x,z-v,2.3,3.56,1.5,c.b+3.96,pi/2,.5)
    stone('sleeper',0,3.56,2.1,.5,.4,3)
    stone('abutment',0,0,3.48,.5,3.56,.24)
    for j in range(30):
        v = .9+.6*j
        stone('flag',-1.5,3.96,v,3,.36,.6,'cloister_floor')
        if 5<=j<17:
            stone('trim',.7,3.96,v,1.4,.36,.6,'cloister_floor')
            stone('guard',1.28,4.32,v,.24,.94,.6)
        else:
            stone('flag',1.5,3.96,v,3,.36,.6,'cloister_floor')
    stone('return',2.2,4.32,3.48,1.6,.94,.24)
    for i in range(24):
        stone('night_stair',2.2,0,3.75+.3*i,1.6,.18*(i+1),.3)
    _barrel(c,x,z,c.b+8.64,'dorter')
    if c.waterworks:
        from .waterworks import drains
        drains(c)
    if c.matins:
        from .matins import passage
        passage(c)


def night_route(c, boxes):
    """Check the two landings and every rise against world-space member bounds."""
    x,z = entrance(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    stops = [(0,0,.3), (0,0,2), (2.2,0,3)]
    stops.extend((2.2,.18*(i+1),3.75+.3*i) for i in range(24))
    stops.extend([(2.2,4.32,11.4),(0,4.32,11.4),(0,4.32,2)])
    for u,y,v in stops:
        p = np.array([x+9.6+u,c.b+y,z-v])
        if not np.any((lo[:,[0,2]]<=p[[0,2]]+1e-5).all(1) &
                      (hi[:,[0,2]]>=p[[0,2]]-1e-5).all(1) & (abs(hi[:,1]-p[1])<1e-5)):
            return False
        if ((lo<p+[.46,2.05,.14]) & (hi>p+[-.46,.001,-.14])).all(1).any():
            return False
    return True
