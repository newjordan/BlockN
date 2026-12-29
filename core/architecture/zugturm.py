"""Zugturm: echelon casemates and a balanced vertical supply tower."""
from math import cos, sin, tau
import trimesh
from .grammar import Bounds
from .historic import Voids, oriented_profile
from .panzerhof import check_routes


def batteries(c, X, Y, N, roof):
    def deck(a,b,z,d,h):
        c.core(X(a),X(b),0,Y(h-.4),N(-d),N(-z),role='crag')
        c.slab('pavement',X(a),X(b),N(-d),N(-z),Y(h-.4),Y(h),module=1)

    def wall(axis,m,u,length,h,t,lights=(),role='hall',depth=1,door=0):
        A,B = (X,N) if axis=='x' else (N,X)
        v = Voids(Y(h))
        for center,r,sill,spring,key in lights:
            v.arch(A(center-m),min(A(r),Y(t-spring)-A(.34)),Y(sill),Y(spring),A(.32),'zug.'+key,'dress')
        if door:
            # Cut back just the magazine-side jamb under a common lintel.
            light=v.specs[0]
            extra=A(length/2)-light['width']/2
            light['width']+=extra
            light['center']-=extra/2
        elif door is None:
            v.rect(A(-4.65),A(.7),Y(16.7),Y(.6),'zug.seat'+key)
        c.run(role,axis,A(m),B(u),A(length),Y(h),Y(t),B(depth),v)

    def part(role,x,z,h,w,d,t,*tag):
        c.member(role,X(x-w/2),X(x+w/2),Y(h),Y(h+t),N(-z-d/2),N(-z+d/2),zug=tag)

    # Each change of axis leaves a broad common throat. The powder chambers
    # run across the road barrel, their springing piers carrying the gun floor.
    for k in range(3):
        a,z=844+18*k,104+3*k
        deck(a,a+18,z-5,z+18,13.4)
        for i in range(18):
            wall('z',-z,a+i+.5,10,13.4,22,
                 [(-z,4 if i%6==0 else 4.3,13.4,17.3,f'road{k}.{i}')],'tower',door=(False,None,True,True,None,False)[i%6])
        for j in range(3):
            part('casement',a+3+6*j,z+4.65,16.7,4,.7,.6,'lintel',k,j)
        for i in range(13):
            r=1 if i==12 else (1.8 if i==0 else 2.52)
            wall('x',a+9,-z-5.5-i,18,13.4,22,
                 [(a+3+6*j,r,15 if i==12 else 13.4,18.8,f'cell{k}.{i}.{j}')
                  for j in range(3)],'curtain')
        c.slab('pavement',X(a),X(a+18),N(-z-18),N(5-z),Y(22),Y(22.4),module=1)
        for edge in (z-4.5,z+17.5):
            wall('x',a+9,-edge,18,22.4,23.3,role='gate')
            for j in range(9):
                wall('x',a+1+2*j,-edge,1,23.3,24.6,role='dress')
        for j in range(3):
            x=a+3+6*j
            for s in (-1,1):
                for i in range(4):
                    for row in range(2):
                        part('gate',x+s*1.7,z+7+2*i,13.4+.52*row,1,1.2,.52,'bin',k,j,s,i,row)
                part('casement',x+s*.52,z+15,22.4,.36,2.8,.58,'trail',k,j,s)
                part('casement',x+s*.52,z+15,22.98,.36,2.8,.52,'cheek',k,j,s)
            for i,(u,d,r) in enumerate(((15.8,4.6,.33),(13.8,.6,.44),(18.25,.3,.4))):
                tube=trimesh.creation.annulus(r_min=X(.15),r_max=X(r),height=N(d),sections=24)
                tube.apply_translation([X(x),Y(23.82),N(-z-u)])
                c.mesh('cannon',tube,zug=('bronze',k,j,i))

    # The platform beds into a shallow pit, flush with the road at rest.
    deck(898,901,103,121,13.4)
    deck(905,910,103,121,13.4)
    deck(901,905,103,108,13.4)
    deck(901,905,112,121,13.4)
    deck(901,905,108,112,13)
    for x in (898.5,909.5):
        lights=[(-110,2.4,h, h+4,f'port{x}.{h}') for h in (13.4,22.4)]
        lights.extend((-u,1.35,29,33,f'crown{x}.{u}') for u in (106,110,114,118))
        wall('z',-112,x,18,13.4,36,lights)
    for z in (103.5,120.5):
        wall('x',904,-z,10,13.4,36,[(x,1.15,h,h+4,f'light{z}.{x}.{h}')
             for x in (901,904,907) for h in (15,22,29)])
    roof(898,910,-121,-103,36,48,axis='z',hip=.38)
    for i in range(8):
        part('casement',901.25+.5*i,110,13,.5,4,.4,'stage',i)
    for i in range(4):
        part('casement',899.25+.5*i,110,21.96,.5,5,.44,'landing',i)
    for j,x in enumerate((902,904)):
        for u in (108.2,111.8):
            part('press_iron',x,u,13.4,.14,.14,4,'hanger',j,u)
        part('press_iron',x,110,17.4,.22,4,.2,'tie',j)
        for i in range(2):
            part('press_iron',x,110,17.6+6.2*i,.09,.09,6.2,'chain',j,i)
        part('press_iron',x,115,26,.09,.09,4,'return',j)
        for i in range(6):
            part('gate',x,115,23+.5*i,1,1,.5,'weight',j,i)
        for i in range(24):
            poly=[(N(r*cos(tau*u/24)),Y(30+r*sin(tau*u/24)))
                  for r,u in ((2.5,i),(2.5,i+1),(2.22,i+1),(2.22,i))]
            c.mesh('press_iron',oriented_profile(poly,X(.36),'z',N(-112.5),X(x)),zug=('rim',j,i))
        part('cannon',x,112.5,29.9,.2,4.5,.2,'spoke',j,0)
        part('cannon',x,112.5,27.75,.2,.2,4.5,'spoke',j,1)
    part('press_iron',904,112.5,29.8,12,.4,.4,'axle')


def mark(p):
    q=p.parameters
    if q.get('keystone') and str(q['opening_id']).startswith('zug.'):
        return ('key',q['opening_id'])
    return q.get('zug')


def intact(parts):
    tags=[t for p in parts if (t:=mark(p))]
    return len(tags)==len(set(tags))==3*(18+39)+30+9*(16+4+3+1)+12+2*38+1


def routes():
    def lane(a,b,z,d,h=13.4):
        return Bounds((a,h,z),(b,h+3,d))
    for k in range(3):
        a,z=844+18*k,104+3*k
        yield lane(a,a+18,z-1,z+1)
        if k:
            yield lane(a,a+3,z-3.6,z+1)
        for j in range(3):
            x=a+3+6*j
            yield lane(x-.9,x+.9,z,z+16.8)
            yield lane(x-1,x+1,z,z+13,22.4)
    yield lane(898,905,109,111)
    yield lane(845,901,109,111,22.4)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>844.001],routes)
