"""Four fan quadrants beyond the old two-bay chapter, now a vestibule."""
from math import pi
import numpy as np
from .abbey import entrance
from .fanvault import fan_courses
from .grammar import Bounds, paved_below
from .historic import hull, sector_mesh


def site(c):
    x,z = entrance(c)
    return x+24.5,z+8.5


def council(c,x,z):
    crown = 9.2
    spring = crown-2.6
    bed = crown+.18

    def block(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    block('council',.25,0,-c.b,14.5,15,c.b,'cloister_floor')
    for s in (-1,1):
        block('return',-7.25,s*5,-c.b,.5,5,c.b,'cloister_floor')
    # Transfer the western half fan across the inner doorway.
    c.arch('cloister_portal',x-7.25,c.b,z,2.6,4.4,.5,.25,pi/2)
    c.portal_infill(x-7.25,z,2.6,4.4,2.5,c.b+bed,pi/2,.5)
    for s in (-1,1):
        block('return',-7.25,s*5,0,.5,5,bed)
        block("quoin",7.25,s*7.25,0,.5,.5,bed)
        for t in (-1,1):
            for across in (False,True):
                u,v = (s*7.25,t*3.5) if across else (t*3.5,s*7.25)
                if across and s<0:
                    continue
                c.window('clerestory_frame',x+u,c.b+1.6,z+v,4.8,6.6,.5,
                         pi/2 if across else 0,lights=3)
                for offset,y,w,h in [(0,0,7,1.6),(0,8.2,7,bed-8.2),
                                     (-2.95,1.6,1.1,6.6),(2.95,1.6,1.1,6.6)]:
                    if across:
                        block('jamb',u,v+offset,y,.5,w,h)
                    else:
                        block('jamb',u+offset,v,y,w,.5,h)

    for u in (-7,0,7):
        for v in (-7,0,7):
            if (u,v)==(-7,0):
                continue
            part = 'respond' if u or v else 'palm'
            for low,high,w in [(0,.3,1.36),(.3,.56,1.1),(.56,spring-.48,.76),
                               (spring-.48,spring-.2,1),(spring-.2,spring,1.3)]:
                c.stack_member('cloister_pier',x+u,c.b+low,z+v,w,w,high-low,
                               'CYLINDER',register=part)
            if u==7 or v:
                for j in range(4):
                    run = 1.44-.28*j
                    a = 7.5+run/2
                    if v:
                        block('counterfort',u,a*v/7,j*2.25,.86,run,2.25,'cloister_spur')
                    else:
                        block('counterfort',a,0,j*2.25,run,.86,2.25,'cloister_spur')

    for half in (-1,1):
        def place(role,mesh,**tags):
            mesh.apply_translation((x+half*3.5,0,z))
            c.mesh('cloister_rib' if role=='rib' else 'cloister_web',mesh,
                   construction='ashlar stack',register='palm_vault',unit=role,
                   course=tags.get('ring',12),cell=(half,tags['bay']),**tags)
        fan_courses(place,3.5,[-7,0,7],7,3.36,2.6,8,c.b+crown,split_heel=True)

    # An interrupted annular step serves the back stalls. Align all radial joints.
    for i in range(48):
        if 22<=i<26:
            continue
        for part,r,R,y,h in [('front',4.3,4.8,0,.45),('tier',4.8,6.2,0,.32),
                             ('back',5.7,6.2,.32,.45),('rail',6,6.2,.77,.63)]:
            m = sector_mesh(x,z,r,R,i*pi/24,(i+1)*pi/24,c.b+y,c.b+y+h)
            c.mesh('cloister_pier',m,register=part,stall=i,construction='ashlar stack',course=0)

    # Mitred slate hips divided along the fall and across each course.
    for j in range(18):
        n = 18-j
        for k in range(n):
            for dx,dz in ((1,0),(0,1),(-1,0),(0,-1)):
                points = []
                for l in (j,j+1):
                    r = 7.74-.42*l
                    for a in (k,k+1):
                        t = r*(2*a/n-1)
                        for h in (0,.17):
                            points.append((x+r*dx-t*dz,c.b+bed+.32*l+h,z+r*dz+t*dx))
                c.mesh('chapter_slate',hull(points),register='hip',course=j,unit='slate')
    block('finial',0,0,bed+5.76,.5,.5,1.4)


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    lanes = [(-15.9,-1.6,-.48,.48)]
    for s in (-2,2):
        lanes.extend([(-2.45,2.45,s-.45,s+.45),(s-.45,s+.45,-2.45,2.45)])
    for a,b,d,e in lanes:
        path = Bounds((x+a,c.b,z+d),(x+b,c.b+2.1,z+e))
        ids = np.where(((lo<path.high)&(hi>np.array(path.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(path,near) or any(path.intersects(box) for box in near):
            yield path
