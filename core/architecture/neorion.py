"""Neorion: twin dromon slips and a common chain house on the western quay."""
from collections import Counter
from math import cos, sin, pi
import numpy as np
from .historic import hull
from .grammar import Bounds, paved_below


WAYS = (-34, -22)


def neorion(c):
    z = c.z0-c.narthex-c.outer

    def mass(x,v,w,d,a,b,role='pier'):
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),dock='masonry')

    def quay(x,v,w,d):
        mass(x,v,w,d,0,3.7,'platform')
        c.slab('floor',x-w/2,x+w/2,z+v-d/2,z+v+d/2,3.7,3.9,1,dock='quay')

    quay(-24,-11,32,6)
    for x in WAYS:
        for i in range(36):
            v = -50+i
            y = .3+i/10
            mass(x,v+.5,8,1,0,y-.2,'platform')
            for j in range(8):
                profile = [(v,y-.2),(v+1,y-.2),(v+1,y+.1),(v,y)]
                c.mesh('floor',c.plate(profile,1,'z',z,x+j-3.5),dock='slip')
            c.arch('window_arch','x',x,z+v+.5,5.35,9,.65,f'yard.roof.{x}.{i}',1)
        for s in (-1,1):
            quay(x+5*s,-32,2,36)
            # Transverse openings between sheds and a crenellated sea front.
            u = x+5.675*s
            for j in range(9):
                v = -48+4*j
                for t in (-1,1):
                    mass(u,v+1.75*t,.65,.5,3.9,7)
                c.arch('window_arch','z',z+v,u,1.5,7,.5,f'yard.side.{x}.{s}.{j}',.65)
            mass(u,-32,.65,36,15,15.8,'cornice')
            for j in range(18):
                mass(u,-49+2*j,.65,1,15.8,16.9)
        for v in (-49.6,-14.4):
            mass(x,v,10.7,.8,15,15.8,'cornice')
            for j in range(5):
                mass(x-4+2*j,v,1,.8,15.8,16.9)

    quay(-28,-2,12,12)
    centre = (-28,z-2)
    sill,base = c.line(10),c.line(14)
    c.curved('choir_wall',centre,6,3.9,sill,[(1.5*pi,3.9,1.65,7,.4,'winch.door')],thick=.9)
    lights = [(k*pi/8,sill,.53,base-1.1,.32,f'winch.light.{k}') for k in range(16)]
    c.curved('choir_wall',centre,6,sill,base,lights,thick=.9)
    c.radial('cornice',centre,6,6.3,base-.3,base)
    c.dome('conch',centre,base,6,.6,dock='shell')
    peak,r = c.dome('deck',centre,base,6.12,.12,dock='lead')
    c.mesh('deck',hull([(-28+r*cos(q),y,z-2+r*sin(q)) for q in np.arange(16)*pi/8
                        for y in (peak,peak+.18)]),dock='cap')

    # Two tangential pulls leave the capstan above head height, then turn
    # twice round stone fairleads to meet the keel axes at the slip heads.
    def cylinder(x,v,r,a,b,part):
        c.mesh('column_shaft',hull([(x+r*cos(q),y,z+v+r*sin(q)) for q in np.arange(16)*pi/8
                                    for y in (a,b)]),dock=part)
    cylinder(-28,-2,.65,3.9,7,'spindle')
    for h in (4,6.1,6.8):
        cylinder(-28,-2,.85,h,h+.16,'flange')
    for s in (-1,1):
        for dx,dv in ((s,0),(0,s)):
            c.add('tie_beam',(-28+1.35*dx,5,z-2+1.35*dv),
                  (.16+1.4*abs(dx),.16,.16+1.4*abs(dv)),dock='bar')
        for d in (.65,6):
            cylinder(-28+s*d,-11,.25,3.9,6.9,'guide')
        for a,b,n in [((.65,-2),(.65,-11),36),((.65,-11),(6,-11),22),((6,-11),(6,-14),12)]:
            dx,dv = ((b[k]-a[k])/n for k in (0,1))
            for i in range(n):
                x,v = a[0]+(i+.5)*dx,a[1]+(i+.5)*dv
                w = .14 if i%2 else .07
                c.add('tie_beam',(-28+s*x,6.5,z+v),(dx or w,.21-w,abs(dv) or w),dock='chain')


def intact(placements):
    parts = Counter(p.parameters.get('dock') for p in placements)
    keys = {p.parameters.get('opening_id') for p in placements if p.parameters.get('keystone')}
    rows = Counter(p.parameters['course'] for p in placements if p.parameters.get('dock') == 'shell')
    return (parts['slip']==576 and parts['chain']==140 and parts['bar']==4 and parts['guide']==4
            and parts['spindle']==parts['cap']==1 and parts['flange']==3
            and len(rows)>1 and len(set(rows.values()))==1
            and all(f'yard.roof.{x}.{i}' in keys for x in WAYS for i in range(36))
            and all(f'yard.side.{x}.{s}.{i}' in keys for x in WAYS for s in (-1,1) for i in range(9)))


def graded(c,tri):
    """Measure upward-facing paving area by metre, not just a bounding ramp."""
    start = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2-50
    faces = tri[(abs(tri[:,:,1]-.3-(tri[:,:,2]-start)/10)<1e-5).all(1)]
    area = np.maximum(0,np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])[:,1])/2
    mid = faces.mean(1)
    return all(np.allclose(np.histogram2d(mid[:,0]-x,mid[:,2]-start,
               bins=(np.arange(-4,5),np.arange(37)),weights=area)[0],1,atol=1e-5) for x in WAYS)


def faults(c,boxes):
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2
    lanes = [(-39,-7,-10,-9.2),(-28.4,-27.6,-10,-4.5),(-30.95,-25.05,-4.95,-4.25),
             (-30.95,-30.25,-4.6,.6),(-25.75,-25.05,-4.6,.6),(-30.95,-25.05,.25,.95)]
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    for x in WAYS:
        for s in (-1,1):
            u = x+4.6*s
            lanes.append((u-.4,u+.4,-50,-9.6))
        for i in range(36):
            v = z-50+i
            boat = Bounds((x-3.8,.41+i/10,v),(x+3.8,7+i/10,v+1))
            if ((lo<np.array(boat.high)-1e-5)&(hi>np.array(boat.low)+1e-5)).all(1).any():
                yield boat
    for a,b,u,v in lanes:
        lane = Bounds((a,3.9,z+u),(b,5.9,z+v))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
