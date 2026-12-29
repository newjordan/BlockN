"""Gusswerk: the parade walk becomes the head station of a bell incline."""
from math import tau
from .grammar import Bounds
from .historic import Voids, oriented_profile, sector_mesh
from .panzerhof import check_routes


def foundry(c, X, Y, N, roof):
    def deck(a,b,z,d,h):
        c.core(X(a),X(b),0,Y(h-.4),N(-d),N(-z),role='crag')
        c.slab('pavement',X(a),X(b),N(-d),N(-z),Y(h-.4),Y(h),module=1)

    def wall(axis,m,u,length,h,t,lights=(),role='hall',depth=1):
        A,B = (X,N) if axis=='x' else (N,X)
        v = Voids(Y(h))
        for center,r,sill,spring,key in lights:
            v.arch(A(center-m),A(r),Y(sill),Y(spring),A(.32),'guss.'+key,'dress')
        c.run(role,axis,A(m),B(u),A(length),Y(h),Y(t),B(depth),v)

    def band(role,x,z,y,t,r,s,w,tag):
        for j in range(16):
            c.mesh(role,sector_mesh(X(x),N(-z),X(r-w),X(r),tau*j/16,tau*(j+1)/16,
                                    Y(y),Y(y+t),X(s-w),X(s)),guss=(*tag,j))

    deck(756,762,99,114,22.4)
    # Three sunken, brick-lined mould beds; the last four treads at each
    # station are flush with its pouring apron. Leave the shaft itself empty.
    for k in range(3):
        a,h=762+16*k,19.4-3*k
        for i in range(16):
            deck(a+i,a+i+1,107,113,h+max(11-i,0)*.25)
        deck(a,a+16,113,115,h)
        deck(a,a+9,115,121,h)
        deck(a+15,a+16,115,121,h)
        deck(a+9,a+15,115,121,h-3)
        deck(a,a+16,121,123,h)
        for z in (115.25,120.75):
            wall('x',a+12,-z,6,h-3,h,role='gate',depth=.5)
        for x in (a+9.25,a+14.75):
            wall('z',-118,x,5,h-3,h,role='gate',depth=.5)
        for j,(r,s) in enumerate(zip((2.3,1.86,1.56,1.42),(1.86,1.56,1.42,1.2))):
            band('gate',a+12,118,h-3+j,1,r,s,.32,('mould',k,j))
        wall('x',a+8,-122.5,16,h,h+1.2,role='curtain')
        c.crenellate('dress','x',X(a),X(a+16),N(-122.5),Y(h+1.2),N(1))

    def grade(x):
        return 22.4-(x-762)*3/16

    def incline(x,z,length,width,offset,height,*tag):
        points=[(X(u),Y(grade(x+u)+offset+v)) for u,v in
                ((0,0),(length,0),(length,height),(0,height))]
        c.mesh('press_iron',oriented_profile(points,N(width),'x',X(x),N(-z)),guss=tag)

    for i in range(48):
        x=762+i
        h=grade(x+1)
        deck(x,x+1,99,107,h-.25)
        for j,z in enumerate((102.8,105.2)):
            c.stack('dress',X(x+.5),Y(h-.25),N(-z),X(1),N(.65),Y(.25))
            poly=[(0,Y(h)),(X(1),Y(h)),(0,Y(grade(x)))]
            c.mesh('dress',oriented_profile(poly,N(.65),'x',X(x),N(-z)),guss=('seat',i,j))
            incline(x,z,1,.28,0,.2,'rail',i,j)
    # A wedge shoe on each runner keeps the load plumb on the 3:16 slope.
    for j,z in enumerate((102.8,105.2)):
        incline(783,z,6,.48,.2,.35,'runner',j)
        for i in range(6):
            x=783+i
            for row in range(3):
                def level(u,n):
                    bottom=grade(x+u)+.55
                    return bottom+(19.2-bottom)*n/3
                poly=[(X(u),Y(level(u,n))) for u,n in ((0,row),(1,row),(1,row+1),(0,row+1))]
                c.mesh('casement',oriented_profile(poly,N(.46),'x',X(x),N(-z)),guss=('shoe',j,i,row))
    for i in range(12):
        x=783+i*.5
        c.member('casement',X(x),X(x+.5),Y(19.2),Y(19.5),N(-106.5),N(-101.5),guss=('bed',i))
    radii=(2.18,2.2,1.8,1.54,1.36,1.27,1.23,1.29,1.2,.96,.22)
    for i,(r,s) in enumerate(zip(radii,radii[1:])):
        band('cannon',786,104,19.5+.38*i,.38,r,s,.2,('bell',i))
    for i in range(7):
        incline(762+3*i,104,3,.09,.6,.09,'hawser',i)
    for j,z in enumerate((102,106)):
        c.stack('tower',X(760),Y(22.4),N(-z),X(1),N(1),Y(2))
    c.member('casement',X(759.7),X(760.3),Y(23.1),Y(23.7),N(-106),N(-102),guss=('drum',))
    c.member('press_iron',X(760),X(762),Y(23),Y(23.09),N(-104.05),N(-103.95),guss=('lead',))

    # Thick springing walls, six flue towers and a continuous barrel whose
    # wide transverse ribs drop below the intervening sandstone webs.
    deck(810,844,94,122,13.4)
    for side,z in enumerate((98,116)):
        for i in range(2):
            wall('x',827,-z-i,32,13.4,30,
                 [(813+4*j,1.38,14.5,21,f'light{side}.{i}.{j}') for j in range(8)])
        for j in range(3):
            x,v=819+8*j,96 if not side else 119
            c.ring('gate',X(x),N(-v),X(1.48),X(.48),Y(13.4),Y(24),
                   gaps=[((-1 if not side else 1)*tau/4,.55,Y(13.4),Y(16))])
            c.ring('gate',X(x),N(-v),X(1.48),X(.4),Y(24),Y(37),top_radius=X(.86))
            c.ring('dress',X(x),N(-v),X(1),X(.54),Y(37),Y(38))
    for i in range(32):
        rib=i%5==0 or i==31
        r=7.4 if rib else 7.65
        c.arch_head('hall','z',N(-107.5),X(811.5+i),X(1),N(r),Y(22),N(8-r),
                    f'guss.vault{i}','dress' if rib else 'tower')
    for x in (810.5,843.5):
        wall('z',-107.5,x,20,13.4,30,[(-104,2.75,13.4,18,f'load{x}'),
             (-110,2.05,13.4,17,f'walk{x}'),(-107.5,2.6,22,25,f'eye{x}')])
    roof(810,844,-117.5,-97.5,30,40,hip=.15)


def mark(p):
    q=p.parameters
    if q.get('keystone') and str(q['opening_id']).startswith('guss.'):
        return ('key',q['opening_id'])
    return q.get('guss')


def intact(parts):
    tags=[t for p in parts if (t:=mark(p))]
    return len(tags)==len(set(tags))==192+96+96+38+12+160+9+32+32+6


def routes():
    def lane(a,b,z,d,h):
        return Bounds((a,h,z),(b,h+3,d))
    yield lane(753,762,109,111,22.4)
    for k in range(3):
        a,h=762+16*k,19.4-3*k
        for i in range(12):
            yield lane(a+i,a+i+1,109,111,h+(11-i)*.25)
        yield lane(a+12,a+16,109,111,h)
        yield lane(a+12,a+14,110,114.8,h)
        yield lane(a+1,a+14,113.3,114.8,h)
        yield lane(a+1,a+8,114,121,h)
    yield lane(810,844,109,111,13.4)
    yield lane(810,844,102.5,105.5,13.4)
    yield lane(812,842,103,114,13.4)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>752.9],routes)
