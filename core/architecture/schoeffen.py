"""Schöffenring: three seigneurial courts over the common radial gaol."""
from collections import Counter
from math import pi, cos, sin
from .historic import sector_mesh
from .kasse import LINE, Z
from .muenzhaus import masonry, SIDES

C = 634
D = pi/36


def hearing(c, X, Y, N, roof):
    wall, floor, block = masonry(c,X,Y,N,'schoeffen')

    def arc(role,i,j,r,R,y,t,tag):
        m = sector_mesh(C,-LINE,r,R,i*D,j*D,y,t)
        a,b,d = m.vertices.T.copy()
        m.vertices[:] = list(zip(X(a),Y(b-8.8),N(d)))
        c.mesh(role,m,inquest=tag)

    # The two routes divide at the east door of the treasury.
    for i in range(7):
        wall(609,Z+i-2.5,18,1,0,15.6,[(0,7.2,0,7.6,.65,f'warrant:{i}')],role='curtain')
    for i in range(4):
        wall(609,Z+i-2.5,18,1,15.6,22.8,[(j*4,1.5,15.6,20.6,.48,f'gallery:{i}:{j}') for j in range(-1,2)])
    floor(609,Z-1,18,4,22.8,23.2)
    for j in SIDES:
        wall(601+.5*j,Z+2.5,1,3,15.6,22.8,axis="z",role="crag")
    floor(601,Z+2.5,2,3,22.8,23.2)
    for i in range(40):
        a,h = 602.2+.4*i,23.02-.18*i
        wall(a,Z+2.5,.4,3,15.6,h-.18,axis='z',role='crag')
        for j in SIDES:
            block('stair',a,Z+2.5+.75*j,.4,1.5,h-.18,h,inquest=('descent',i,j))
        for dh in (0,.5):
            block('dress',a,Z+3.88,.4,.24,h+dh,h+dh+.5)
            block('dress',a,Z+.88,.4,.24,23.2+dh,23.7+dh)
    wall(609,Z-2.8,18,.4,23.2,24.3,role='dress')

    for i in range(32):
        wall(C,Z+i-15.5,32,1,0,15.6,[(j*10,4,0,10,.64,f'crypt:{i}:{j}') for j in (-1,0,1)],role='tuf')
    floor(C,Z,32,32,15.6,16)
    floor(C,Z,32,32,22.8,23.2)
    for j in SIDES:
        wall(C,Z+j*15.5,32,1,16,22.8,[(4*i,.57,18,21,.4,f'vent:{j}:{i}') for i in range(-3,4)])
        wall(C+j*15.5,Z,1,30,16,22.8,[( -2.5,1.35,16,20,.5,'gaol')] if j<0 else [],'z')
        for k in SIDES:
            wall(C+11*j,Z+15.5*k,10,1,23.2,24.4,role='dress')
            if j == k == 1:  # Serving bridge replaces the south-east parapet return.
                wall(C+15.5,Z+12.5,1,5,23.2,24.4,axis="z",role="dress")
                continue
            wall(C+15.5*j,Z+10.5*k,1,9,23.2,24.4,axis='z',role='dress')
    # Ten cells share eleven bearing fins and a barred inner circumference.
    for i in range(-30,31,6):
        for q in range(5):
            for h in range(10):
                arc('tower',i-.28,i+.28,8+1.35*q,9.35+1.35*q,16+.68*h,16.68+.68*h,('fin',i,q,h))
        if i<30:
            for q in range(1,18):
                a = i+q/3
                for h in range(4):
                    arc('press_iron',a-.06,a+.06,8,8.15,16+1.7*h,17.7+1.7*h,('bar',i,q,h))
            for h in (17,19,21):
                for q in range(3):
                    arc('framing',i+2*q,i+2*q+2,7.9,8.2,h,h+.14,('lock',i,q,h))
    for i in range(12):
        for h in range(10):
            arc('dress',6*i,6*i+6,.01,2,16+.68*h,16.68+.68*h,('pier',i,h))
    # Split each quadrant by a narrow climbing gangway, two steps per tier.
    for k in range(4):
        for i in range(2,16):
            a = 18*k+i
            for q in range(12):
                r = 5+.65*q
                h = 23.2+.18*(q+1 if i in (8,9) else 2*(q//2+1))
                arc('stair' if i in (8,9) else 'dress',a,a+1,r,r+.65,23.2,h,('tier',a,q))
                if q%2 and i not in (8,9):
                    arc('basalt',a,a+1,r,r+.65,h,h+.36,('seat',a,q))

    # Three independent barrel halls, each opening directly onto the ring.
    for k,(dx,dz) in enumerate(((0,-1),(1,0),(0,1))):
        def local(u,v,w,d):
            return C+dx*v+dz*u,Z+dz*v-dx*u,w if dz else d,d if dz else w
        along = 'x' if dz else 'z'
        for i in range(14):
            wall(*local(0,16.5+i,12,1),0,22.8,[(0,4.65,0,16,.52,f'rock:{k}:{i}')],along,'curtain')
            wall(*local(0,16.5+i,12,1),35,40.8,[(0,4.94,35,35.1,.58,f'lid:{k}:{i}')],along)
        floor(*local(0,23,12,14),22.8,23.2)
        for j in SIDES:
            wall(*local(j*5.5,23,1,14),23.2,35,[(3*i,1,25,32,.46,f'light:{k}:{j}:{i}') for i in range(-1,2)],'z' if dz else 'x')
            wall(*local(0,23+j*6.5,10,1),23.2,35,[(0,3.3,23.2 if j<0 else 26,30,.6,f'bench:{k}:{j}')],along)
        for i in range(-2,3):
            for dh in (0,.48):
                block('tower',*local(1.5*i,25,1.5,.8),23.2+dh,23.68+dh)
            block('basalt',*local(1.5*i,25,1.5,1),24.16,24.36,inquest=('desk',k,i))
            block('framing',*local(1.5*i,27,1,1),23.2,23.8)
            block('pinnacle',*local(1.5*i,27.45,1,.12),23.8,25.4-.3*abs(i),inquest=('chair',k,i))
        x,z,w,d = local(0,23,12,14)
        roof(x-w/2,x+w/2,-LINE+Z-z-d/2,-LINE+Z-z+d/2,32,47+4*k,axis='z' if dz else 'x',hip=.36)


def mark(p):
    a = p.parameters
    return ('key',a['opening_id']) if a.get('schoeffen') and a.get('keystone') else a.get('inquest')


def intact(parts):
    tags = Counter(t for p in parts if (t:=mark(p)))
    counts = Counter(t[0] for t in tags)
    return all(n==1 for n in tags.values()) and counts == dict(key=238,descent=80,fin=550,bar=680,lock=90,pier=120,tier=672,seat=288,desk=15,chair=15)


def route():
    for i in range(76):
        yield 597+i*.5,LINE,23.2
    for i in range(1,6):
        yield 601,LINE+i*.5,23.2
    for i in range(40):
        for j in SIDES:
            yield 602.2+.4*i,LINE+2.5+.6*j,23.02-.18*i
    for i in range(21):
        yield 618.2+.5*i,LINE+2.5,16
    for i in range(144):
        yield C+6*cos(i*D/2),LINE-6*sin(i*D/2),16
    for k in range(4):
        a = (18*k+8.5)*D
        for i in range(12):
            r = 5.325+.65*i
            yield C+r*cos(a),LINE-r*sin(a),23.38+.18*i
        if k<3:
            for i in range(49):
                yield C+.5*i*sin(k*pi/2),LINE-.5*i*cos(k*pi/2),23.2
