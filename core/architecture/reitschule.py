"""Reitschule: the battery turn leads through a rising barrel to the royal manège."""
from .grammar import Bounds
from .historic import Voids, oriented_profile
from .panzerhof import check_routes


def riding_school(c, X, Y, N, roof):
    def wall(axis, mid, cross, length, base, top, depth, openings=()):
        A,B = (X,N) if axis == 'x' else (N,X)
        v = Voids(Y(base))
        for offset,r,sill,spring,key in openings:
            v.arch(A(offset),min(A(r),Y(top-spring-.6)),Y(sill),Y(spring),A(.36),key,'rib')
        c.run('hall',axis,A(mid),B(cross),A(length),Y(base),Y(top),B(depth),v,ride_key=True)

    # Level spring courses step with the hoofway. The sloping flags meet edge to edge.
    for i in range(24):
        x,h = 106+i,12+i/6
        c.core(X(x),X(x+1),0,Y(h-.4),N(-117),N(-109),role='curtain')
        for j in range(8):
            poly = [(0,Y(h-.4)),(X(1),Y(h-.4)),(X(1),Y(h+1/6)),(0,Y(h))]
            c.mesh('stair',oriented_profile(poly,N(1),'x',X(x),N(-109.5-j)),ride=('flag',i,j))
        wall('z',-113,x+.5,8,h,h+8,1,[(0,3,h,h+4,f'hoof:{i}')])
        for s in (-1,1):
            wall('x',x+.5,-113+s*3.6,1,h+8,h+9, .8)

    # Six parallel cliff passages underneath both yards and the sand floor.
    for j in range(35):
        wall('x',154,-87.75-1.5*j if j<34 else -138.5,48,0,15.6,1.5 if j<34 else 1,
             [(8*i-20,3,0,11,f'cliff:{j}:{i}') for i in range(6)])
    c.slab('pavement',X(130),X(178),N(-139),N(-87),Y(15.6),Y(16))
    for s in (-1,1):
        z = 113+10*s
        openings = []
        for i in range(8):
            x = 133+6*i
            openings.extend([(x-154,2,16,21,f'gate:{s}:{i}'),
                             (x-154,1.75,24,28,f'light:{s}:{i}')])
            wall('x',x+2.85,-z-s*.85,1,16,31,1)
            c.lathe('dress',X(x+2.85),N(-z-s*.85),[(Y(31),X(.55)),(Y(35),X(.04))],sides=8)
        # Only six ground bays open onto the sand; behind the tribune use windows.
        openings = [(a,r,22 if a>12 and sill==16 else sill,25 if a>12 and sill==16 else spring,key)
                    for a,r,sill,spring,key in openings if a<=12 or sill==16]
        wall('x',154,-z,48,16,31,1,openings)
        yard = z+8*s
        for x in (130.5,177.5):
            wall('z',-yard,x,16,16,21,1,[(0,2,17,18.3,f'yard:{s}:{x}')])
        wall('x',154,-z-15.5*s,48,16,23,1,
             [(4*i-22,1,18,21,f'vent:{s}:{i}') for i in range(12)])
        wall('x',154,-z-9*s,48,16,23,.8,
             [(4*i-22,1.48,16,20,f'stall:{s}:{i}') for i in range(12)])
        for i in range(1,12):
            wall('z',-z-12.2*s,130.5+47*i/12,5.6,16,18,.46)
        for i in range(12):
            x = 132+4*i
            for dz,h,w in ((14,16.6,1),(13.6,17,.2),(14.4,17,.2)):
                a = z+dz*s
                c.member('dress',X(x-1.25),X(x+1.25),Y(16 if w==1 else 16.6),Y(h),
                         N(-a-w/2),N(-a+w/2),ride=('manger',s,i,dz))
        for x in (130.5,177.5):
            wall('z',-z-12*s,x,6,16,23,.75)
        roof(130,178,-z-12.5*s-3.5,-z-12.5*s+3.5,23,28,hip=.08)
    for x in (130.5,177.5):
        lights = [(4*i-8,1.28,24,28,f'rose:{x}:{i}') for i in range(5)]
        if x<140:
            lights.append((0,3,16,20,'entry'))
        wall('z',-113,x,20,16,31,1,lights)
    roof(130,178,-123,-103,31,44,hip=.15)

    # Four stone bleachers each served by a five-rise flight and level landing.
    for i in range(4):
        x,h = 165+3*i,17+i
        for s in (-1,1):
            z = 113+5*s
            c.core(X(x),X(x+3),Y(16),Y(h),N(-z-4),N(-z+4),role='dress')
            for j in range(3):
                a = z+2.4*(j-1)
                c.member('roof',X(x+.4),X(x+1),Y(h),Y(h+.48),N(-a-1),N(-a+1),ride=('seat',i,s,j))
                wall('z',-a,x+1.1,2,h,h+1,.2)
        for j in range(5):
            a = x+.32*j
            c.member('stair',X(a),X(a+.32),Y(h-1),Y(h-.8+.2*j),N(-114),N(-112),ride=('rise',i,j))
        for z in (-112.5,-113.5):
            wall('x',x+2.3,z,1.4,h-1,h,1)
        if i:
            c.core(X(x),X(x+3),Y(16),Y(h-1),N(-114),N(-112),role='dress')


def intact(parts):
    keys, pieces = set(),set()
    for p in parts:
        q = p.parameters
        if q.get('ride_key') and q.get('keystone'):
            keys.add(q['opening_id'])
        if 'ride' in q:
            pieces.add(q['ride'])
    sides = (-1,1)
    return (keys == {'entry'} | {f'hoof:{i}' for i in range(24)} |
            {f'cliff:{j}:{i}' for j in range(35) for i in range(6)} |
            {f'{k}:{s}:{i}' for s in sides for k,n in [('gate',8),('light',6),('vent',12),('stall',12)] for i in range(n)} |
            {f'rose:{x}:{i}' for x in (130.5,177.5) for i in range(5)} |
            {f'yard:{s}:{x}' for s in sides for x in (130.5,177.5)} and
            pieces == {('flag',i,j) for i in range(24) for j in range(8)} |
            {('rise',i,j) for i in range(4) for j in range(5)} |
            {('seat',i,s,j) for i in range(4) for s in sides for j in range(3)} |
            {('manger',s,i,d) for s in sides for i in range(12) for d in (14,13.6,14.4)})


def routes():
    def lane(a,b,h,z,d):
        return Bounds((a,h,z),(b,h+3.5,d))
    yield lane(103,106,12,111.5,114.5)
    for i in range(24):
        yield lane(106+i,107+i,12+(i+1)/6,111.5,114.5)
    yield lane(130,165,16,111.5,114.5)
    for i in range(6):
        yield lane(132+6*i,134+6*i,16,98,128)
    for s in (-1,1):
        z = 113+s*15
        yield lane(131,177,16,z-1,z+1)
        for i in range(12):
            yield lane(131.2+4*i,132.8+4*i,16,min(z,z+s*7),max(z,z+s*7))
    for i in range(4):
        x = 165+3*i
        for j in range(5):
            yield lane(x+.32*j,x+.32*(j+1),16.2+i+.2*j,112.2,113.8)
        yield lane(x+1.6,x+3,17+i,104.5,121.5)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>103 and b.high[2]>87],routes)
