"""Double şerefe stairs and open marble şadırvan of the imperial avlu."""
from math import cos, sin, pi, tau
import numpy as np
from .historic import sector_mesh

P = tau/24


def tower(m, k, x, z, top):
    host = m.host('minaret_wall')
    start = k*pi+2*P
    def stone(role, j, r, R, y, h, **tags):
        a = start+j*P
        m.mesh(role, sector_mesh(x,z,r,R,a,a+P,y,y+h), **tags)

    # Four sectors form each landing; the inner string beds into a solid newel.
    for turn in range(10):
        base = m.y_f+4*turn
        for lift in (0,2):
            m.drum('column_shaft', x,z,base+lift,base+lift+2,.39, newel=(k,turn,lift))
        for j in range(24):
            for row in range(8):
                if j >= 20 and turn in (0,6,9) and row < 5:
                    continue
                if j in (5,14) and 3 <= row-j//5 <= 4:
                    continue
                R = 2.34-.005*(8*turn+row)
                a = start+j*P
                m.mesh('minaret_wall', sector_mesh(x,z,1.62,R,a,a+P,base+row/2,
                       base+(row+1)/2,outer_top=R-.005), host_id=host)
            if j >= 20 and turn:
                stone('paving',j,.34,2.18 if turn in (0,6,9) else 1.7,base-.28,.28,
                      landing=(k,turn,j))
            if j < 20 and turn < 9:
                stone('paving',j,.34,1.71,base+.2*(j+1)-.28,.28,tread=(k,turn,j))
        if turn in (6,9):
            balcony = m.host('sherefe')
            for j in range(24):
                for i in range(5):
                    stone('sherefe',j,1.89,2.4+.32*i,base-1.5+.3*i,.3,
                          host_id=balcony, corbel=(k,turn,j,i))
                stone('faience',j,3.49,3.68,base,.94,guard=(k,turn,j))
                stone('capital',j,3.44,3.72,base+.94,.13)
    for i in range(18):
        h = (top-40-m.y_f)/18
        R = 1.94-.035*i
        for j in range(24):
            a = start+j*P
            y = m.y_f+40+i*h
            m.mesh('minaret_wall',sector_mesh(x,z,R-.36,R,a,a+P,y,y+h,R-.395,R-.035),host_id=host)


def fountain(m, z):
    m.drum('fountain',0,z,.12,.33,1.22,sides=8,construction='octagonal fountain')
    m.drum('faience',0,z,.33,.89,1.22,sides=8)
    for j in range(8):
        a = j*pi/4
        m.mesh('fountain',sector_mesh(0,z,1.2,1.65,a,a+pi/4,.12,.33,segments=1))
        m.mesh('faience',sector_mesh(0,z,1.2,1.34,a,a+pi/4,.33,.89,segments=1))
        m.column(3*cos(a),z+3*sin(a))
        for i in range(3):
            m.mesh('fountain',sector_mesh(0,z,1.34,1.56,a,a+pi/4,.33+.22*i,.55+.22*i,segments=1),
                   basin=(j,i))
        b = a+pi/8
        m.drum('finial',1.5*cos(b),z+1.5*sin(b),.81,.97,.13,sides=8)
        # Radial arcade: turn a local vertical arch onto each chord.
        before = len(m.placements)
        m.arch_ring("arcade_arch","z",z,3*cos(pi/8),.91,2.72,.24,f"water.{j}",thick=.42)
        m.turn_by(before,b,0,z)
    m.ring('faience',0,z,3.21,.62,3.81,4.24)
    m.dome('fountain_dome',(0,z),4.18,3.08,.22)


def intact(ps):
    from itertools import product
    for tag, axes in [('newel',(range(2),range(10),(0,2))), ('tread',(range(2),range(9),range(20))),
                      ('landing',(range(2),range(1,10),range(20,24))),
                      ('guard',(range(2),(6,9),range(24))),
                      ('corbel',(range(2),(6,9),range(24),range(5))),
                      ('basin',(range(8),range(3)))]:
        if {tuple(p.parameters[tag]) for p in ps if tag in p.parameters} != set(product(*axes)):
            return False
    return all(sum(p.parameters.get('opening_id')==f'water.{i}' for p in ps)==11 for i in range(8))


def clear(m, boxes):
    """Probe the walking line on each tread, across both sills and around each balcony."""
    all_boxes = np.asarray(boxes)
    for k,(x,z) in enumerate(m.minaret_places()[:2]):
        b = all_boxes[((all_boxes[:,1,0]>x-5)&(all_boxes[:,0,0]<x+5)&
                       (all_boxes[:,1,2]>z-4)&(all_boxes[:,0,2]<z+4))]
        # A wedge's bounding box crosses adjacent treads. Match each bed to
        # its exact design bounds before removing it from the obstacle set.
        # Successive beds on the same ray have 4 - .28 m clear height.
        beds = set()
        for turn in range(10):
            for j in range(24):
                if (j>=20 and not turn) or (j<20 and turn==9):
                    continue
                y = m.y_f+4*turn+(.2*(j+1) if j<20 else 0)
                R = 1.71 if j<20 else 2.18 if turn in (6,9) else 1.7
                ray = [(x+r*cos(a),z+r*sin(a)) for r in (.34,R)
                       for a in (k*pi+(j+2)*P,k*pi+(j+3)*P)]
                u,v = zip(*ray)
                expected = [[min(u),y-.28,min(v)],[max(u),y,max(v)]]
                ids = np.flatnonzero((abs(b-expected)<.0001).all((1,2)))
                if len(ids)!=1:
                    return False
                beds.add(ids[0])
        b = np.delete(b,list(beds),0)
        def free(a,r,y,w):
            u,v = x+r*cos(a+k*pi),z+r*sin(a+k*pi)
            ok = not np.any(np.all((b[:,0]<[u+w,y+2.12,v+w]) & (b[:,1]>[u-w,y+.03,v-w]),axis=1))
            return ok
        for turn in range(10):
            y = m.y_f+turn*4
            if turn in (0,6,9) and not all(free(0,r,y,.23) for r in np.arange(1,3 if turn else 5,.3)):
                return False
            if turn in (6,9) and not all(free(j*P/2,2.76,y,.14) for j in range(48)):
                return False
            if not all(free((j-1.5)*P,1.04,y,.16) for j in range(4)):
                return False
            if turn<9 and not all(free((j+2.5)*P,1.04,y+.2*(j+1),.16) for j in range(20)):
                return False
    return True
