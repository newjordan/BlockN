"""North Palas: glazed causeway, hypocaust basilica and climbing citrus walks."""
from math import ceil, sin, cos, pi
from .historic import Voids, oriented_profile, hull
from .grammar import Bounds, paved_below


def garden(c,X,Y,Z):
    def x(u):
        return X(u-62)

    def bed(role,a,b,l,r,h,t,**tags):
        n = ceil((t-h)/.7)
        for i in range(n):
            c.slab(role,x(a),x(b),Z(l),Z(r),Y(h+i*(t-h)/n),Y(h+(i+1)*(t-h)/n),**tags)

    def arches(axis,u,z,w,h,t,n,r):
        along,cross,f,d = (x(u),Z(z),X,Z(.8)) if axis=='x' else (Z(z),x(u),Z,X(.8))
        v = Voids(Y(h))
        for i in range(n):
            v.arch(f((i-(n-1)/2)*w/n),f(r),Y(h),Y(t)-f(r)-.7,.3,
                   f'palm:{u}:{z}:{h}:{i}','rib')
        c.run('tower' if h<20 else 'hall',axis,along,cross,f(w),Y(h),Y(t),d,v,
              grade='concept',palm_arch=True)

    def glass(u,start,length,h,r,rise,n):
        for i in range(length):
            for j in range(n):
                profile = [(X((r+d*.24)*cos(k*pi/n)),Y(h+(rise+d*.24)*sin(k*pi/n)))
                           for k,d in ((j,0),(j,1),(j+1,1),(j+1,0))]
                role = 'gold' if j==n//2 else 'rib' if i%4==0 else 'pane'
                c.mesh(role,oriented_profile(profile,Z(1),'x',x(u),Z(start+i+.5)),
                       palm_glass=(u,start,i,j))

    # The skewed portal meets a square bridge on a broad sill.
    bed('pavement',-2,2,11.6,36,21.65,22.05)
    for s in (-1,1):
        arches('z',2*s,24,24,-11,10,3,3.27)
        arches('z',2*s,24,24,10,21.65,6,1.45)
        arches('z',2*s,24.5,23,22.05,26.75,6,1.34)
        bed('dress',2*s-.35,2*s+.35,13,36,22.05,23)
        bed('pane',2*s-.08,2*s+.08,13,36,23,26.45)
    glass(0,13,23,26.75,2,1.8,13)
    # Two orders of viaduct below a continuous furnace floor.
    for z in range(37,85,3):
        for h,t in ((-11,5),(5,20.05)):
            arches('x',0,z,24,h,t,5,1.9)
    bed('terrace',-12,12,36,84,20.05,20.45)
    for z in range(36,61,4):
        bed('rib',-12,12,z,z+.4,20.45,21.65)
    for i in range(6):
        z = 38+4*i
        bed('gate',-13,13,z-1,z+1,20.45,20.65,palm_fire=i)
        for s in (-1,1):
            bed('rib',-13,13,z+s*.9-.15,z+s*.9+.15,20.65,21.65)
        # Outboard hollow stacks, open at the flue throat only.
        bed('tower',-14,-12,z-1.1,z+1.1,-11,20.45)
        for s in (-1,1):
            bed('dress',-14,-12,z+s*.92-.18,z+s*.92+.18,20.45,33)
        for a,h in ((-14,20.45),(-12.36,21.65)):
            bed('rib',a,a+.36,z-.74,z+.74,h,33)
        for a in (-9,-3,3,9):
            c.lathe('gate',x(a),Z(z),[(Y(20.65),X(.24)),(Y(21.65),X(.24))])
    bed('pavement',-12,12,36,60,21.65,22.05)
    for z in (36.4,59.6):
        arches('x',0,z,24,22.05,30.05,5,1.8)
        arches('x',0,z,12,30.05,36.05,3,1.45)
    for s in (-1,1):
        for a in (6,11.6):
            arches('z',a*s,48,22.4,22.05,30.05,6,1.36)
        arches('z',6*s,48,22.4,30.05,36.05,12,.64)
        glass(8.8*s,36,24,30.05,2.8,2.2,13)
        for z in range(40,57,4):
            a = 3.6*s
            c.lathe('gate',x(a),Z(z),[(Y(22.05),X(.84)),(Y(22.85),X(1)),
                    (Y(23),X(.27)),(Y(30),X(.18))],palm_trunk=(s,z))
            for j in range(12):
                t = j*pi/6
                points = [(x(a+r*cos(t)-w*sin(t)),Y(h),Z(z+r*sin(t)+w*cos(t)))
                          for r,w,h in ((0,0,30),(1,.32,30.8),(1,-.32,30.8),(1,0,31),(2,0,29.6))]
                c.mesh('serpent',hull(points),frond=(s,z,j))
    glass(0,36,24,36.05,6,5,27)
    for j in range(3):
        l = 60+8*j
        h = 22.05+j*1.8
        bed('terrace',-12,12,l,l+8,20.45,h)
        for i in range(10):
            bed('stair',-2,2,l+.4*i,l+.4*i+.4,h,h+.18*(i+1),palm_step=(j,i))
        bed('pavement',-2,2,l+4,l+8,h,h+1.8)
        for s in (-1,1):
            a,b = sorted((2*s,12*s))
            bed('pavement',a,b,l,l+8,h,h+1.8)
            bed('dress',11.6*s-.3,11.6*s+.3,l,l+8,h+1.8,h+2.8)
            for z in (l+1.6,l+6.7):
                for u in (3,5.5,8,10.5):
                    if j==2 and s==-1 and z>82 and u in (5.5,8):
                        u += -.36 if u==5.5 else .36
                    c.lathe('gate',x(u*s),Z(z),[(Y(h+1.8),X(.46)),(Y(h+2.5),X(.6)),(Y(h+2.65),X(.1)),(Y(h+3.5),X(.1))])
                    c.lathe('serpent',x(u*s),Z(z),[(Y(h+3.5),X(.42)),(Y(h+4),X(.94)),(Y(h+4.6),X(.36))])
                    for k in range(6):
                        t = k*pi/3
                        c.drum('gold',x(u*s+.91*cos(t)),Z(z+.91*sin(t)),Y(h+3.9),Y(h+4.13),X(.14),sides=8,fruit=(j,s,z,u,k))
    for a,b in ((-12,-8),(-5.5,12)):
        bed('dress',a,b,83.6,84,27.45,28.45)
    from .victoria import conservatory
    conservatory(c,X,Y,Z)


def signature(p):
    q = p.parameters
    if q.get('palm_arch') and q.get('keystone'):
        return 'key',q['opening_id']
    for tag in ('palm_glass','frond','fruit','palm_step','palm_fire','palm_trunk'):
        if tag in q:
            return tag,q[tag]


def intact(parts):
    groups = {k:set() for k in ('key','palm_glass','frond','fruit','palm_step','palm_fire','palm_trunk')}
    for p in parts:
        pair = signature(p)
        if pair:
            groups[pair[0]].add(pair[1])
    return [len(v) for v in groups.values()]==[254,1571,120,288,30,6,10]


def route():
    def lane(a,b,l,r,h):
        return Bounds((a-62,h+12,-r),(b-62,h+14.05,-l))
    # Follow the bent west aisle out past the stair cheek.
    for i in range(23):
        z = 3+.5*i
        u = 1+(.8-.165*(z-3))*2/3
        yield lane(u-.32,u+.32,z-2.77,z-2.19,22.05)
    yield lane(-.35,.65,11.8,60,22.05)
    yield lane(-10,10,45.6,46.5,22.05)
    for j in range(3):
        z = 60+j*8
        h = 22.05+j*1.8
        for i in range(10):
            yield lane(-.5,.5,z+i*.4,z+i*.4+.4,h+.18*(i+1))
        yield lane(-.5,.5,z+4,z+(8 if j<2 else 7.5),h+1.8)
        yield lane(-11,11,z+4.3,z+5.3,h+1.8)


def clear(boxes):
    for f in route():
        near = [b for b in boxes if b.overlap(f,0)>0 and b.overlap(f,2)>0]
        if not paved_below(f,near) or any(b.intersects(f) for b in near):
            return False
    return True
