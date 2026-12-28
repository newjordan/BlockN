"""Swan court: two inclined barrels leading to a circular turning room."""
from math import cos, pi, sin
from .historic import Voids, oriented_profile
from .grammar import Bounds, paved_below


def court(c, X, Y, Z):
    # The western fan meets the existing red gate at lower ward level.
    for a,b,w,h in [(68,82,9,.1),(112,134,11,3.1),(134,140,8,3.1)]:
        for z in range(-w,w,4):
            c.run('tower','x',X((a+b)/2),Z(z+.45),X(b-a),0,Y(h-.55),Z(.9),grade='concept')
        for z in (-w,w):
            c.run('tower','x',X((a+b)/2),Z(z),X(b-a),0,Y(h+1),Z(.65),grade='concept')
        for x in (a+.4,b-.4):
            c.run('tower','z',0,X(x),Z(2*w),0,Y(h-.55),X(.8),grade='concept')
        c.slab('pavement',X(a),X(b),Z(-w),Z(w),Y(h-.55),Y(h),coach_bed=a)
    c.run('dress','z',0,X(140),Z(16),Y(3.1),Y(4.2),X(.5))
    for s in (-1,1):
        mid=5*s
        # The longitudinal viaduct cheeks share six transverse openings.
        for edge in (mid-2.75,mid+2.75):
            v=Voids(0)
            for j in range(6):
                v.arch(X(5*j-12.5),X(1.8),0,Y(-4),.32,f'coach:{edge}:{j}','dress')
            c.run('tower','x',X(97),Z(edge),X(30),0,Y(-.45),Z(.82),v,coach_arch=True)
        for i in range(30):
            x=82+i
            h=.1+i/10
            # Each road stone has a sloping top and a level bearing.
            for j in range(6):
                profile=[(0,Y(h-.55)),(X(1),Y(h-.55)),(X(1),Y(h+.1)),(0,Y(h))]
                c.mesh('terrace',oriented_profile(profile,Z(1),'x',X(x),Z(mid+j-2.5)),coach_flag=(s,i,j))
            for edge in (mid-2.75,mid+2.75):
                if i:
                    c.run('tower','x',X(x+.5),Z(edge),X(1),Y(-.45),Y(h-.55),Z(.82))
                c.run('dress','x',X(x+.5),Z(edge),X(1),Y(h),Y(h+1),Z(.68))
                if i%5 in (0,4):
                    c.run('hall','x',X(x+.5),Z(edge),X(1),Y(h+1),Y(h+3.85),Z(.82))
                c.run('cornice','x',X(x+.5),Z(edge),X(1),Y(h+3.55),Y(h+4),Z(.85))
            for k in range(17):
                profile=[]
                for n,r in ((k,2.44),(k,3),(k+1,3),(k+1,2.44)):
                    t=pi*n/17
                    profile.append((Z(r*cos(t)),Y(h+3.8+r*sin(t))))
                mesh=oriented_profile(profile,X(1),'z',Z(mid),X(x+.5))
                mesh.vertices[:,1]+=(mesh.vertices[:,0]-X(x))*(Y(.1)-Y(0))/X(1)
                c.mesh('gate' if i%5==0 else 'dress',mesh,coach_ring=(s,i,k))

    # Four portals in a radial drum: paired traffic mouths and two exits
    # towards the covered belvedere. A stepped lantern caps the conical roof.
    radius=min(X(10.8),Z(10.8))
    gaps=[(a+d*.51,.265,Y(3.1),Y(9.8)) for a in (0,pi) for d in (-1,1)]
    c.ring('hall',X(123),0,radius,.86,Y(3.1),Y(10),gaps=gaps)
    c.ring('cornice',X(123),0,radius+.26,1.2,Y(10),Y(10.6))
    c.ring('tower',X(123),0,radius,.75,Y(10.6),Y(14),
           gaps=[(i*pi/12,.083,Y(10.95),Y(13.55)) for i in range(24)])
    for i in range(32):
        a,b=i*pi/16,(i+1)*pi/16
        c.roof_plane('spire',[(X(123)+r*cos(t),Y(h),r*sin(t)) for r,h,t in
                     ((radius+.45,14,a),(radius+.45,14,b),(1.9,21,b),(1.9,21,a))],coach_facet=i)
    c.ring('dress',X(123),0,2,.46,Y(20.9),Y(23),gaps=[(i*pi/4,.2,Y(21.3),Y(22.7)) for i in range(8)])
    c.ring('spire',X(123),0,2.25,.19,Y(23),Y(27),top_radius=.24)
    for x in (134.5,139.5):
        v=Voids(Y(3.1))
        for j in range(5):
            v.arch(Z((j-2)*3),Z(1.16),Y(3.1),Y(6.6),.23,f'coach:{x}:{j}','gate')
        c.run('hall','z',0,X(x),Z(16),Y(3.1),Y(8.5),X(.7),v,coach_arch=True)
        c.roof_plane('roof',[(X(u),Y(h),Z(z)) for u,h,z in
                      ((x,8.5,-8),(x,8.5,8),(137,11,8),(137,11,-8))])


def intact(parts):
    tags=[p.parameters for p in parts]
    return (all({tuple(p[key]) for p in tags if key in p}==
                {(s,i,k) for s in (-1,1) for i in range(30) for k in range(n)}
                for key,n in [('coach_ring',17),('coach_flag',6)])
            and {p['coach_facet'] for p in tags if 'coach_facet' in p}==set(range(32))
            and len({p['opening_id'] for p in tags if p.get('coach_arch') and p.get('keystone')})==34)


def route():
    yield Bounds((66,12.1,-1.3),(79,15.5,1.3))
    yield Bounds((73,12.1,-6.3),(79,15.5,6.3))
    for s in (-1,1):
        z=s*5
        yield Bounds((73,12.1,z-1.3),(82,15.5,z+1.3))
        for i in range(30):
            y=12.2+i/10
            yield Bounds((82+i,y,z-1.3),(83+i,y+3.4,z+1.3))
        yield Bounds((112,15.1,z-1.3),(130,18.5,z+1.3))
        yield Bounds((128,15.1,s*5.9-.5),(137,17.4,s*5.9+.5))
    yield Bounds((119,15.1,-6.3),(128,18.5,6.3))
    yield Bounds((136,15.1,-6.4),(138,17.4,6.4))


def clear(boxes):
    nearby=[b for b in boxes if b.high[0]>66 and b.high[1]>12 and b.low[1]<19]
    for f in route():
        local=[b for b in nearby if b.overlap(f,0)>1e-5 and b.overlap(f,2)>1e-5]
        if not paved_below(f,local) or any(f.intersects(b) for b in local):
            return False
    return True
