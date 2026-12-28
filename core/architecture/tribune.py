"""Porphyra: three inclined barrels lead to a screened imperial loge."""
from math import pi, sin, cos
import numpy as np
from .grammar import Bounds, paved_below
from .historic import hull


def runs():
    # Centreline, start station, direction, initial elevation above court.
    yield -4, -6, -1, 0
    yield -8, -24, 1, 2
    yield -12, -6, -1, 4


def tribune(c):
    z = c.z0-c.narthex-c.outer
    f = c.y_f
    top = f+6

    def mass(x,v,w,d,a,b,role='pier'):
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),tribune='bed')

    def terrace(x,v,w,d,y):
        mass(x,v,w,d,0,y-.12,'platform')
        c.slab('floor',x-w/2,x+w/2,z+v-d/2,z+v+d/2,y-.12,y,1,tribune='landing')

    # Ground court, open to the west under the tribune.
    terrace(-2,-4,8,4,f)
    terrace(0,-19,4,26,f)
    c.slab('platform',-2,2,z-2,z-c.e,0,f-.12)
    c.slab('floor',-2,2,z-2,z,f-.12,f)
    for x,v,w,h in [(-6,-26,8,2),(-10,-4,8,4),(-12,-26,4,6)]:
        terrace(x,v,w,4,f+h)
        if h != 6:
            mass(x,v+(1.75 if v==-4 else -1.75),w,.5,f+h,f+h+1)
        for s in (-1,1):
            mass(x+s*(w/2-.25),v,.5,3,f+h,f+h+1)

    # Each paving stone and each voussoir is sheared to the same 1:9 grade.
    angles = c.sectors(2,.5)
    for x,start,direction,h in runs():
        for i in range(18):
            a = z+start+direction*i
            b = a+direction
            y = f+h+i/9
            mass(x,(a+b)/2-z,4,1,0,y-.18)
            def wedge(role,left,width,low,high,part):
                bed = low if part == "ramp" else low+1/9
                poly = [(a,low),(b,bed),(b,high+1/9),(a,high)]
                c.mesh(role,c.plate(poly,width,'z',0,left+width/2),tribune=part)
            for j in range(4):
                wedge('floor',x-2+j,1,y-.18,y,'ramp')
            for s in (-1,1):
                for k in range(6):
                    wedge('pier',x+1.75*s-.25,.5,y+.4*k,y+.4*(k+1),'cheek')
            for k,(p,q) in enumerate(zip(angles,angles[1:])):
                outline = [(r*cos(t),y+2.4+r*sin(t)) for r,ts in
                           [(2,(p,(p+q)/2,q)),(1.5,(q,(p+q)/2,p))] for t in ts]
                mesh = c.plate(outline,1,'x',x,(a+b)/2)
                mesh.vertices[:,1] += (mesh.vertices[:,2]-a)*direction/9
                c.mesh('vault',mesh,tribune='barrel',course=k)

    # Four bridge bays. The two upper arcades leave a door at either end.
    for j in range(4):
        x = -12+4*j
        for k in range(5):
            c.arch('window_arch','x',x,z-31.6+.8*k,1.5,top-2.2,.5,f'loge.base.{j}.{k}',.8)
        for s in (-1,1):
            mass(x+s*1.75,-30,.5,4,0,top-2.2)
        c.slab('floor',x-2,x+2,z-32,z-28,top-.2,top,1,tribune='bridge')
        for s in (-1,1):
            v = -30+s*1.7
            c.arch('window_arch','x',x,z+v,1.5,top+2.5,.5,f'loge.screen.{j}.{s}',.6)
            for t in (-1,1):
                mass(x+t*1.75,v,.5,.6,top,top+2.5,'column_shaft')
            if (j,s) in ((0,1),(3,-1)):
                continue
            mass(x,v,3,.3,top,top+.35,'column_base')
            for k in range(7):
                c.add('column_shaft',(x+.46*(k-3),top+1,z+v),(.1,1.3,.2),tribune='grille')
            for k in range(3):
                c.add('capital',(x,top+.55+.55*k,z+v),(3,.1,.24),tribune='rail')
    c.barrel('z',z-30,-14,2,1.4,.6,spring=top+4.5,tribune='canopy')

    centre = (0,z-38)
    terrace(0,-38,12,12,top)
    sill,base = c.line(top+4.5),c.line(top+9)
    c.curved('choir_wall',centre,6,top,sill,[(pi/2,top,1,top+2.3,.35,'loge.door')],thick=.9)
    for s in (-1,1):
        mass(s*1.175,-32.45,.35,.9,top,top+2.3)
    lights = [(k*pi/6,sill,.52,base-1.2,.25,f'loge.light.{k}') for k in range(12)]
    c.curved('choir_wall',centre,6,sill,base,lights,thick=.9)
    c.radial('cornice',centre,6,6.25,base-.32,base)
    c.dome('conch',centre,base,6,.55,tribune='shell')
    peak,r = c.dome('deck',centre,base,6.12,.12,tribune='lead')
    c.mesh('deck',hull([(r*cos(q),y,z-38+r*sin(q)) for q in np.arange(16)*pi/8
                        for y in (peak,peak+.18)]),tribune='cap')
    mass(0,-41,2,1,top,top+1,'column_base')
    mass(0,-41,2.4,1.2,top+1,top+1.16,'capital')


def faults(c,boxes):
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2
    f = c.y_f
    lanes = [(-.4,.4,-32,.5,0),(-4.4,.4,-4.4,-3.6,0),(-4.4,-3.6,-6,-4,0),
             (-8.4,-3.6,-26.4,-24,2),(-12.4,-7.6,-6,-3.6,4),
             (-12.4,-11.6,-30,-24,6),(-12.4,.4,-30.4,-29.6,6),(-.4,.4,-40,-30,6)]
    for x,start,direction,h in runs():
        for i in range(18):
            v = start+direction*(i+.5)
            lanes.append((x-.4,x+.4,v-.5,v+.5,h+(i+1)/9))
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    for a,b,u,v,h in lanes:
        # Ramp boxes terminate at the uphill edge of each flag.
        lane = Bounds((a,f+h,z+u),(b,f+h+2,z+v))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane


def graded(c, triangles):
    """Require a full square metre of projected sloping surface at every station."""
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2
    mid = triangles.mean(axis=1)
    for x,start,direction,h in runs():
        station = (mid[:,2]-z-start)*direction
        mask = (abs(mid[:,0]-x)<2) & (station>0) & (station<18)
        faces = triangles[mask]
        u = (faces[:,:,2]-z-start)*direction
        on_grade = (abs(faces[:,:,1]-c.y_f-h-u/9)<1e-5).all(axis=1)
        faces = faces[on_grade]
        area = np.maximum(0,np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])[:,1])/2
        totals = np.histogram2d(faces[:,:,0].mean(axis=1)-x,u[on_grade].mean(axis=1),
                                bins=(np.arange(-2,3),np.arange(19)),weights=area)[0]
        if not np.allclose(totals,1,atol=1e-5):
            return False
    return True
