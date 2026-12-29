"""Schienenburg: a four-stop artillery incline from the Brunnenstein leat."""
import trimesh
from .grammar import Bounds
from .historic import Voids, oriented_profile
from .panzerhof import check_routes

SIDES = (-1, 1)


def arsenal(c, X, Y, N, roof):
    def deck(a,b,z,d,h):
        c.core(X(a),X(b),0,Y(h-.4),N(-d),N(-z),role='crag')
        c.slab('pavement',X(a),X(b),N(-d),N(-z),Y(h-.4),Y(h),module=1)

    def wall(axis,m,u,length,h,t,lights=(),role='hall',depth=1):
        A,B = (X,N) if axis=='x' else (N,X)
        v = Voids(Y(h))
        for center,r,sill,spring,key in lights:
            v.arch(A(center-m),min(A(r),Y(t-spring-.4)),Y(sill),Y(spring),A(.3),'bahn.'+key,'rib')
        c.run(role,axis,A(m),B(u),A(length),Y(h),Y(t),B(depth),v)

    def piece(role,x,z,h,w,d,t,*tag):
        # Divide even freestanding racks and gun cradles into liftable courses.
        rows = 2 if role in ('gate','tower') and t>.65 else 1
        spans = 2 if role in ('gate','tower') and d>1.3 else 1
        for row in range(rows):
            for i in range(spans):
                edge = z-d/2+i*d/spans
                c.member(role,X(x-w/2),X(x+w/2),Y(h+row*t/rows),Y(h+(row+1)*t/rows),
                         N(-edge-d/spans),N(-edge),bahn=(*tag,row,i))

    # Paired lancets under a common relieving arch; keep two bays free for dispatch.
    deck(606,626,99,129,31.4)
    for s in SIDES:
        x = 616+9.5*s
        windows = []
        for j in range(6):
            z = (101.3,106,110.7,115.4,120.1,126)[j] if s>0 else 101.5+5*j
            if s==1 and j in (3,4):
                windows.append((-z,2,31.4,36,f'dock{j}'))
                continue
            windows.append((-z,1.86,33,41,f'light{s}.{j}'))
            wall('z',-z,x,.24,33,39,role='dress',depth=.6)
            for k in SIDES:
                a = -z+.93*k
                wall('z',a,x,1.86,39,41,[(a,.69,39,39.9,f'fork{s}.{j}.{k}')],'dress',.6)
            # Bronze standards on stepped plinths inside the windows.
            for i in range(3):
                piece('dress',616+7*s,z,31.4+.36*i,2-.3*i,2-.3*i,.36,'base',s,j,i)
            piece('pinnacle',616+7*s,z,32.48,.12,.12,5,'staff',s,j)
            for i in range(3):
                piece('framing',616+7*s,z,35+i*.7,.14,1.48,.7,'banner',s,j,i)
        wall('z',-114,x,30,31.4,44,windows)
        for j in range(7):
            z = 99.5+j*29/6
            wall('x',616+8.75*s,-z,.5,31.4,44,role='dress')
            c.lathe('pinnacle',X(x),N(-z),[(Y(44),X(.48)),(Y(45.5),X(.06))])
        lights = [(611,2,31.4,36,'leat')] if s>0 else []
        lights.extend((616+4*j,1.23,38.5,41,f'cler{s}.{j}') for j in range(-1,2))
        wall('x',616,-114-14.5*s,18,31.4,44,lights)
    roof(606,626,-129,-99,44,53,axis='z',hip=.18)

    for k in range(4):
        a,h = 626+20*k,31.4-3*k
        deck(a,a+20,93,113,h)
        # Deep repeated arches form three barrels; narrow mouths at both ends.
        for i in range(12):
            r = 1.32 if i in (0,11) else 2.38
            lights = [(a+4+6*j,r,h if i else h+1.4,h+2.5,f'mag{k}.{i}.{j}') for j in range(3)]
            wall('x',a+10,-93.5-i,20,h,h+5.8,lights,'curtain')
        c.slab('pavement',X(a),X(a+20),N(-105),N(-93),Y(h+5.8),Y(h+6.2),module=1)
        for j in range(3):
            x = a+4+6*j
            for side in SIDES:
                for i in range(4):
                    piece('gate',x+side*1.62,96+2*i,h,1,1.45,1.2,'store',k,j,side,i)
            g = x+2
            for side in SIDES:
                piece('tower',g+.53*side,111,h,.38,2.4,1.28,'cheek',k,j,side)
            piece('gate',g,111,h+1.12,1.4,2.4,.16,'saddle',k,j)
            for i,(z,d,r) in enumerate(((111,4.6,.29),(109,.6,.43),(113.15,.32,.38))):
                tube=trimesh.creation.annulus(r_min=X(.16),r_max=X(r),height=N(d),sections=24)
                tube.apply_translation([X(g),Y(h+1.56),N(-z)])
                c.mesh('cannon',tube,bahn=('gun',k,j,i))
        for z,y in ((93.5,h+6.2),(112.5,h)):
            start = 3 if z>110 else 0
            wall("x",a+10+start/2,-z,20-start,y,y+.92,role="tower")
            for i in range(2 if start else 0,10):
                wall('x',a+1+2*i,-z,1,y+.92,y+1.91,role='dress')
        # Stop at the head of each flight. The last apron is entirely level.
        for i in range(20):
            x = a+i
            drop = .2 if i>=5 and k<3 else 0
            y = h-drop*(i-4)
            deck(x,x+1,113,117,y)
            c.core(X(x),X(x+1),0,Y(y-.4),N(-123),N(-117),role='crag')
            for j in range(6):
                profile=[(0,Y(y-.4)),(X(1),Y(y-.4)),(X(1),Y(y)),(0,Y(y+drop))]
                c.mesh('stair',oriented_profile(profile,N(1),'x',X(x),N(-117.5-j)),bahn=('bed',k,i,j))
            for s in SIDES:
                profile=[(X(u),Y(y+drop*(1-u)+v)) for u,v in ((0,0),(1,0),(1,.18),(0,.18))]
                c.mesh('press_iron',oriented_profile(profile,N(.18),'x',X(x),N(-120+s)),bahn=('rail',k,i,s))
            piece('tower',x+.5,122.6,y,1,.8,1.3,'guard',k,i)
        for s in SIDES:
            for t in SIDES:
                wheel=trimesh.creation.cylinder(radius=Y(.45),height=N(.26),sections=24)
                wheel.apply_translation([X(a+2.5+t),Y(h+.63),N(-120+s)])
                c.mesh('press_iron',wheel,bahn=('wheel',k,s,t))
            piece('casement',a+2.5,120+s,h+1.08,3.6,.42,.32,'beam',k,s)
        for i in range(6):
            piece('framing',a+1+.6*i,120,h+1.4,.6,2.8,.2,'car',k,i)
        for t in SIDES:
            piece('gate',a+2.5+t*.78,120,h+1.6,1.48,1.7,1,'load',k,t)


def mark(p):
    q=p.parameters
    if q.get('keystone') and str(q['opening_id']).startswith('bahn.'):
        return ('key',q['opening_id'])
    return q.get('bahn')


def intact(parts):
    tags=[t for p in parts if (t:=mark(p))]
    return len(tags)==len(set(tags))==183+70+4*(96+30+9+200+20)


def routes():
    def lane(a,b,z,d,h=31.4):
        return Bounds((a,h,z),(b,h+2.3,d))
    yield lane(610.4,611.6,114,131)
    yield lane(611,627,114.5,115.5)
    for k in range(4):
        a,h=626+20*k,31.4-3*k
        for i in range(20):
            yield lane(a+i,a+i+1,114.5,115.5,h-(.2*max(0,i-4) if k<3 else 0))
        yield lane(a+1.3,a+2.5,107,115,h)
        yield lane(a+2,a+17,106.1,107.8,h)
        for j in range(3):
            x=a+4+j*6
            yield lane(x-.6,x+.6,95,107,h)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>605 and b.low[2]<132],routes)
