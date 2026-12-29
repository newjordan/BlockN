"""Victoria: an iron winter nave on two great stone spans beyond the Palmenhof."""
from math import ceil, cos, sin, pi
from .historic import Voids, oriented_profile, hull
from .grammar import Bounds, paved_below

AXIS = -68.75
H = 27.45


def conservatory(c,X,Y,Z):
    c.PALETTE.update(myrtle=(37,115,79,255), citrus=(250,151,32,255), pane=(126,194,208,255),
                     firebrick=(165,78,58,255))

    def x(a):
        return X(AXIS+a)

    def bed(role,a,b,l,r,h,t,**tags):
        n = ceil((Y(t)-Y(h))/.65)
        for j in range(n):
            c.slab(role,x(min(a,b)),x(max(a,b)),Z(l),Z(r),Y(h+(t-h)*j/n),Y(h+(t-h)*(j+1)/n),**tags)

    def wall(axis,u,z,w,h,t,n,r):
        along,cross,f,d = (x(u),Z(z),X,Z(.9)) if axis=='x' else (Z(z),x(u),Z,X(.9))
        v = Voids(Y(h))
        for j in range(n):
            v.arch(f(w*((j+.5)/n-.5)),f(r),Y(h),Y(t)-f(r)-1.1,.65 if r>4 else .29,
                   f'victoria:{axis}:{u}:{z}:{h}:{j}','rib')
        c.run('tower',axis,along,cross,f(w),Y(h),Y(t),d,v,grade='concept',vic_arch=True)

    # Four parallel bridge webs, small relieving arches above the main crowns.
    for a in (-7.5,-2.5,2.5,7.5):
        wall('z',a,102,36,-12,18,2,7.65)
        wall('z',a,102,36,18,H-.45,9,1.46)
    bed('terrace',-8,8,84,120,H-.45,H)
    for z in (84.45,119.55):
        wall('x',0,z,16,H,H+8,3,1.95)
        wall('x',0,z,16,H+8,H+11,9,.58)
    for s in (-1,1):
        wall('z',7.5*s,102,34.2,H,H+8,9,1.25)
        bed('dress',7*s,8*s,84,120,H,H+1)
        bed('pane',7.43*s,7.57*s,85,119,H+1,H+8)
        bed('pane',7.43*s,7.57*s,84,120,H+8,H+11)
        for i in range(10):
            z = 84+4*i
            bed('press_iron',7.3*s,7.7*s,z-.13,z+.13,H+8,H+11)
        for i in range(8):
            z,u = 88+4*i,4.4*s
            c.lathe('gate',x(u),Z(z),[(Y(H),X(.87)),(Y(H+1),X(1.1)),(Y(H+1.2),X(.32)),
                    (Y(H+10),X(.22))],vic_tree=(s,i))
            for k in range(11):
                t = 2*pi*k/11
                points = [(x(u+r*cos(t)-w*sin(t)),Y(H+h),Z(z+r*sin(t)+w*cos(t)))
                          for r,w,h in ((0,0,10),(1.4,.4,11),(1.4,-.4,11),(1.4,0,11.3),(2.5,0,9.4))]
                c.mesh('myrtle',hull(points))
    # Segmental bows stand proud of the glazing. Close the lunettes in vertical strips.
    for j in range(24):
        def point(k,d):
            return X((7.5+d)*cos(k*pi/24)),Y(H+11+(6+d)*sin(k*pi/24))
        for i in range(19):
            rib = i%2==0
            profile = [point(k,d) for k,d in ((j,0),(j,.34 if rib else .09),
                                              (j+1,.34 if rib else .09),(j+1,0))]
            c.mesh('press_iron' if rib else 'pane',oriented_profile(profile,Z(.26 if rib else 3.74),
                   'x',x(0),Z(84+i*2)),vic_bow=(i,j))
        a,b = point(j,0),point(j+1,0)
        for z in (84.3,119.7):
            c.mesh('pane',oriented_profile([a,b,(b[0],Y(H+10.95)),(a[0],Y(H+10.95))],Z(.1),'x',x(0),Z(z)))
    # Hollow firebrick heating channels below the citrus beds.
    for i in range(3):
        l,h = 120+i*12,H+1.8*i
        for z in range(l+1,l+12,3):
            wall('x',0,z,24,-12,10,5,1.8)
            wall('x',0,z,24,10,h-2.45,5,1.8)
        bed('terrace',-12,12,l,l+12,h-2.45,h-2)
        bed('pavement',-12,12,l,l+12,h-.4,h)
        for u in range(-11,12,2):
            bed('rib',u-.2,u+.2,l,l+12,h-2,h-.4)
        for s in (-1,1):
            for u in (2,11.5):
                wall('z',u*s,l+6,12,h,h+7,3,1.35)
            bed('pane',11.4*s,11.6*s,l,l+12,h,h+7)
            bed('roof',1.5*s,12*s,l,l+12,h+7,h+7.4)
            bed('pavement',1.5*s,12*s,l,l+12,h+1.4,h+1.8)
            for u in (1.7,6,11.5):
                bed('firebrick',(u-.16)*s,(u+.16)*s,l,l+12,h,h+1.4,vic_flue=(i,s,u))
            for u in (4.6,9):
                bed('gate',(u-.8)*s,(u+.8)*s,l+.25,l+1.75,h,h+.2,vic_hearth=(i,s,u))
                for dz in (.2,11.8):
                    bed('firebrick',(u-.9)*s,(u+.9)*s,l+dz-.15,l+dz+.15,h,h+1.4)
            for dz in (2,6,10):
                for u in (4.6,9):
                    c.lathe('gate',x(u*s),Z(l+dz),[(Y(h+1.8),X(.6)),(Y(h+2.5),X(.75)),
                            (Y(h+2.6),X(.14)),(Y(h+3.6),X(.14))])
                    c.lathe('myrtle',x(u*s),Z(l+dz),[(Y(h+3.6),X(.55)),(Y(h+4.4),X(1.1)),(Y(h+5.2),X(.5))])
                    for k in range(8):
                        t = k*pi/4
                        c.drum('citrus',x(u*s+cos(t)),Z(l+dz+sin(t)),Y(h+4.2),Y(h+4.5),X(.19),sides=8)
        for j in range(10):
            bed('stair',-1.5,1.5,l+.4*j,l+.4*(j+1),h,h+.18*(j+1),vic_rise=(i,j))
        bed('pavement',-1.5,1.5,l+4,l+12,h,h+1.8)
    for a,b in ((-12,-1.5),(1.5,12)):
        bed('dress',a,b,155.6,156,H+5.4,H+6.4)


COUNTS = dict(vic_key=44+24+18+120+36,vic_bow=456,vic_hearth=12,vic_tree=16,vic_flue=18,vic_rise=30)


def signature(p):
    q = p.parameters
    if q.get('vic_arch') and q.get('keystone'):
        return 'vic_key',q['opening_id']
    for key in COUNTS:
        if key in q:
            return key,q[key]


def intact(parts):
    groups = {k:set() for k in COUNTS}
    for p in parts:
        pair = signature(p)
        if pair:
            groups[pair[0]].add(pair[1])
    return all(len(groups[k])==n for k,n in COUNTS.items())


def route():
    def lane(a,b,l,r,h):
        return Bounds((AXIS+a,h+12,-r),(AXIS+b,h+14.05,-l))
    yield lane(-.35,.35,80.6,120,H)
    yield lane(-6,6,97.55,98.45,H)
    for i in range(3):
        l,h = 120+12*i,H+1.8*i
        for j in range(10):
            yield lane(-.4,.4,l+.4*j,l+.4*(j+1),h+.18*(j+1))
        yield lane(-.4,.4,l+4,l+(11.5 if i==2 else 12),h+1.8)
        yield lane(-3.2,3.2,l+5.6,l+6.4,h+1.8)
        for s in (-1,1):
            yield lane(2.95*s-.32,2.95*s+.32,l+5.6,l+8.4,h+1.8)
            yield lane(min(2.65*s,10*s),max(2.65*s,10*s),l+7.6,l+8.4,h+1.8)
def clear(boxes):
    for f in route():
        near = [b for b in boxes if b.overlap(f,0)>0 and b.overlap(f,2)>0]
        if not paved_below(f,near) or any(b.intersects(f) for b in near):
            return False
    return True
