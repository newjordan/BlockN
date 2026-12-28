"""Hall infirmary: twelve private recesses opening onto a processional nave."""
from math import pi
import numpy as np

from .abbey import entrance
from .cathedral import pointed_arc
from .ribvault import web_courses


def site(c):
    x, z = entrance(c)
    return x+6, z+21


def ward(c):
    x, z = site(c)
    spring = c.b+4.2
    arc = pointed_arc(2, 2.6, 8)
    profile = [(1+u/2, spring+y) for u, y in arc[:9]]

    def block(part, u, base, v, w, h, d, role='cloister_pier'):
        c.ashlar(role, (x+u, c.b+base+h/2, z+v), (w,h,d), register=part)

    # Covered link aligned on the last full cloister bay.
    block('link', 0,-c.b,-2.3, 2.8,c.b,3.4,'cloister_floor')
    for s in (-1,1):
        block('parapet', s*1.25,0,-2.3, .3,.82,3.4)
        for v in (-3.8,-2.3,-.8):
            block('link_post', s*1.25,.82,v, .3,1.98,.3)
        block('bearer', s*1.25,2.8,-2.3, .36,.32,3.4)
    for j in range(5):
        block('cover', 0,3.12,-3.66+j*.68, 2.8,.26,.68,'chapter_slate')
    block('ward', 0,-c.b,12, 13.2,c.b,25.2,'cloister_floor')
    c.arch('cloister_portal',x,c.b,z-.3,2.8,4,.6,.23)
    c.portal_infill(x,z-.3,2.8,4,2,spring,depth=.6)

    def light(u, v, angle):
        c.window('clerestory_frame',x+u,c.b+1.2,z+v,2.4,3,.6,angle,lights=2)
        w,d = (.6,4) if angle else (4,.6)
        block('sill',u,0,v,w,1.2,d)
        for s in (-1,1):
            offset = 1.6*s
            block('jamb',u+(0 if angle else offset),1.2,v+(offset if angle else 0),
                  .6 if angle else .8,3,.8 if angle else .6)

    # The end webs terminate on pointed lunettes, not square wall heads.
    def lunette(u,v,angle):
        for half in (arc[:9],arc[8:]):
            c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x+u,spring,z+v,angle)

    for v in (-.3,24.3):
        for u in (-4,0,4):
            if (c.physic or c.lazarus or c.watermill or c.dovecote or c.raphael) and not u and v>0:
                c.arch('cloister_portal',x,c.b,z+v,3.8,4.2,.6,.22)
                c.portal_infill(x,z+v,3.8,4.2,2,spring,depth=.6)
            elif u or v>0:
                light(u,v,0)
            if not ((c.physic or c.lazarus or c.watermill or c.dovecote or c.raphael) and not u and v>0):
                lunette(u,v,0)
        for s in (-1,1):
            block('quoin',6.3*s,0,v,.6,4.2,.6)

    for s in (-1,1):
        for j in range(7):
            v = 4*j
            for y,h,w in [(0,.32,.92),(.32,3.56,.54),(3.88,.32,.94)]:
                block('springer',2*s,y,v,w,h,w)
            for k in range(0 if c.physic and s>0 and 1<=j<=5 else 3):
                reach = 1.2-.32*k
                block('spur',s*(6.6+reach/2),1.4*k,v,reach,1.4,.72,'cloister_spur')
            if 0<j<6:
                block('partition',4.2*s,0,v,3.6,1.86,.22)
                block('coping',4.2*s,1.86,v,3.6,.14,.29,'cloister_spur')
            if j==6:
                continue
            v += 2
            if c.physic and s>0 and j in (1,4):
                c.arch('cloister_portal',x+6.3,c.b,z+v,2.6,4.2,.6,.22,pi/2)
                c.portal_infill(x+6.3,z+v,2.6,4.2,2,spring,pi/2,.6)
            else:
                light(6.3*s,v,pi/2)
            lunette(6.3*s,v,pi/2)
            # Foot passage continues through the screen, beside the pallet.
            for k in (-1,1):
                block('screen',2*s,0,v+k*1.2,.22,1.18,1.04)
                c.arch('cloister_portal',x+2*s,c.b+1.18,z+v+k*1.2,1.04,1.12,.22,.12,pi/2)
            block('pallet',4.44*s,0,v+.99,2.54,.46,1.05)
            block('bolster',5.4*s,.46,v+.99,.46,.18,1,'cloister_spur')
            block('locker',5.42*s,0,v-1.1,.76,.82,.74)

    for j in range(7):
        v = z+4*j
        for u in (-4,0,4):
            c.rib('cloister_rib',[(x+u+a,spring+y,v) for a,y in arc],.15)
            if j==6:
                continue
            for s in (-1,1):
                for half in (arc[:9],arc[8:]):
                    c.rib("cloister_rib",[(x+u+a,spring+y,v+2+s*a) for a,y in half],.115)
            block("boss",u,6.5,4*j+2,.46,.32,.46,"cloister_spur")
            for course, mesh in web_courses(profile,2,v,v+4,.18):
                mesh.apply_translation([x+u,0,0])
                c.mesh('cloister_web',mesh,construction='ashlar stack',unit='web',
                       register='ward_web',cell=(u,j),course=course)
        if j<6:
            for u in (-6,-2,2,6):
                c.rib('cloister_rib',[(x+u,spring+y,v+2+a) for a,y in arc],.15)

    if c.raphael:
        from .raphael import hospital
        hospital(c)
    if c.dovecote:
        from .columba import grange
        grange(c)
    if c.watermill:
        from .watermill import mill
        mill(c)
    if c.lazarus:
        from .lazarus import hospital
        hospital(c)
    if c.physic:
        from .physic import precinct
        precinct(c,x,z)


def rounds(c, boxes):
    """Continuous clearance plus supported landings from walk to all twelve beds."""
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    if ((lo<[.58,2.05,23.6]) & (hi>[-.58,.001,-6])).all(1).any():
        return False
    floor = abs(hi[:,1])<1e-5
    for v in range(-6,24):
        if not (floor & (lo[:,0]<=0) & (hi[:,0]>=0) & (lo[:,2]<=v+1e-5) & (hi[:,2]>=v-1e-5)).any():
            return False
    for v in range(2,24,4):
        if ((lo<[4.9,2.05,v+.41]) & (hi>[-4.9,.001,v-.41])).all(1).any():
            return False
    return True
