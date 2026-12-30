"""Greifenring: the north flight axis of the Hohenzollern east battery."""
from math import pi
from .historic import Voids, sector_mesh
from .grammar import Bounds
from .panzerhof import check_routes

H = 22.4


def falconry(c, X, Y, N, roof):
    def bed(a,b,z,d,h):
        c.core(X(a),X(b),0,Y(h-.4),N(-d),N(-z),role='crag')
        c.slab('pavement',X(a),X(b),N(-d),N(-z),Y(h-.4),Y(h),module=1)

    def wall(axis,m,u,length,h,t,ports=(),role='hall'):
        A,B = (X,N) if axis=='x' else (N,X)
        v = Voids(Y(h))
        for i,(p,sill,spring,r) in enumerate(ports):
            v.arch(A(p-m),min(A(r),Y(t-spring)-A(.34)),Y(sill),Y(spring),A(.32),
                   f'greif.{axis}.{m}.{u}.{h}.{i}','dress')
        c.run(role,axis,A(m),B(u),A(length),Y(h),Y(t),B(1),v)

    # The lower terrace meets the lift's east door; each higher one has
    # two open lure stands looking back down the stair.
    for j in range(3):
        h,z = 13.4+3*j,106-16*j
        bed(910,934,z,z+8,h)
        for s in (-1,1):
            x=922+8*s
            wall('z',-z-4,x,8,h,h+5,[(-z-4, h,h+2.3,2)])
            roof(x-.6,x+.6,-z-8,-z,h+5,h+6,axis='z',hip=.1)
            for d in (z+.5,z+7.5):
                wall('x',x,-d,8,h,h+1.1)
            if j or s==1:
                wall('z',-z-4,922+s*11.5,6,h,h+1.1)
            c.lathe('casement',X(922+5*s),N(-z-2.25),[(Y(h+t),X(r)) for t,r in
                    ((0,.6),(.4,.35),(2,.15),(2.3,.65),(2.5,.65))],course=.3)
        if not j:
            wall('x',922,-113.5,8,h,h+1.1)
        for i in range(16):
            y,d=h+3*(i+1)/16,z-.5*i
            c.core(X(918),X(926),0,Y(y-.4),N(-d),N(.5-d),role='crag')
            for k in range(8):
                c.member('stair',X(918+k),X(919+k),Y(y-.4),Y(y),N(-d),N(.5-d),greif=('step',j,i,k))
            for x in (918.5,925.5):
                wall('z',.25-d,x,.5,y,y+1)

    # Twelve wedge rooms. Leave the polar gaps open for the flight path.
    bed(910,934,42,66,H)
    def stone(role,r,b,a,d,y,t,**kw):
        mesh=sector_mesh(0,0,r,b,a,d,0,Y(t),segments=2)
        mesh.apply_scale([X(1),1,N(1)])
        mesh.apply_translation([X(922),Y(y),N(-54)])
        c.mesh(role,mesh,**kw)

    pitch=pi/9
    for s in (0,1):
        for j in range(7):
            a=pi*s+(j-3)*pitch
            for k in range(6):
                for i in range(10):
                    stone('tower',5+k,6+k,a-.022,a+.022,H+.5*i,.5)
            if j==6:
                continue
            # Slotted backs, a shelf perch, and lengths of slate.
            for k in range(4):
                lo=a+.022+k*(pitch-.044)/4
                hi=lo+(pitch-.044)/4
                for i in range(10):
                    if k in (1,2) and 4<=i<=7:
                        continue
                    stone('hall',10.4,11,lo,hi,H+.5*i,.5)
                stone('dress',9.4,10.4,lo,hi,H+1.7,.3,greif=('shelf',s,j,k))
                for i in range(6):
                    stone('roof',5+i,6+i,lo-(.022 if k==0 else 0),hi+(.022 if k==3 else 0),H+5,.32,greif=('cap',s,j,k,i))

    # Three deep transverse spans beneath paired six-light arcades.
    for x in range(918,926):
        wall('z',-30,x+.5,24,0,H-.4,[(-d,0,18,3.2) for d in (22,30,38)],'curtain')
    c.slab('pavement',X(918),X(926),N(-42),N(-18),Y(H-.4),Y(H),module=1)
    for x in (918.5,925.5):
        wall('z',-30,x,24,H,29,[(-d,H+1,26,1.5) for d in range(20,42,4)])
    roof(918,926,-42,-18,29,34,axis='z',hip=.1)

    # High hunt nave: round-headed diaphragm arches over the central aisle,
    # flanked by low side ranges and a second, luminous order above them.
    bed(910,934,-8,18,H)
    for z in (-7.5,17.5):
        wall('x',922,-z,24,H,31,[(x,H+1,28,1.7) for x in (913,931)]+[(922,H,27,3)])
        wall('x',922,-z,12,31,39,[(x,32,36,1.35) for x in (918.5,922,925.5)])
    for s in (-1,1):
        lights=[(-d,H+1,28,1.7) for d in (-4,2,8,14)]
        wall('z',-5,922+s*11.5,24,H,31,lights)
        wall('z',-5,922+s*5.5,24,H,39,
             [(p,H,28,r+.5) for p,_,_,r in lights]+[(p,34,36.5,r) for p,_,_,r in lights])
        roof(919+9*s,925+9*s,-18,8,31,33.5,axis='z',hip=.1)
    for z in (-1,5,11):
        wall('x',922,-z,10,H,39,[(922,H,32,4.2)],'gate')
    roof(916,928,-18,8,39,49,axis='z',hip=.18)


def mark(p):
    q=p.parameters
    if q.get('keystone') and str(q['opening_id']).startswith('greif.'):
        return ('key',q['opening_id'])
    return q.get('greif')


def intact(parts):
    tags=[t for p in parts if (t:=mark(p))]
    return len(tags)==len(set(tags))==384+12*28+6+24+12+12+24+3


def routes():
    def lane(x,b,z,d,h):
        return Bounds((x,h,z),(b,h+2.5,d))
    yield lane(910,923,109,111,13.4)
    for j in range(3):
        h,z=13.4+3*j,106-16*j
        yield lane(921,923,z,z+(8 if j else 7),h)
        for i in range(16):
            d=z-.5*i
            yield lane(921,923,d-.5,d,h+3*(i+1)/16)
    yield lane(921,923,-7,66,H)
    for d in (-4,2,8,14):
        yield lane(912,932,d-.9,d+.9,H)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>910.001],routes)
