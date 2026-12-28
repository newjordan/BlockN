"""Kundry — scenery works between Lohengrin's trap cellar and the fly grid."""
from math import ceil, cos, pi, sin
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile
from .lohengrin import CENTER, SIDES


def workshops(c,X,Y,Z):
    def x(a):
        return X(CENTER+a)

    def bed(role,a,b,l,r,h,t,**tags):
        n = ceil((Y(t)-Y(h))/.6)
        for j in range(n):
            c.slab(role,x(min(a,b)),x(max(a,b)),Z(-r),Z(-l),
                   Y(h+(t-h)*j/n),Y(h+(t-h)*(j+1)/n),**tags)

    def arcade(axis,at,width,h,t,centers,radius,spring,sill=0):
        along,cross,scale = (x(0),Z(-at),X) if axis=='x' else (Z(-92.4),x(at),Z)
        v = Voids(Y(h))
        for j,a in enumerate(centers):
            v.arch(scale(a),min(scale(radius),Y(t)-Y(spring)-.38),Y(h+sill),Y(spring),
                   .32,f'fly:{axis}:{at}:{h}:{j}','gold' if h>=22 else 'rib')
        c.run('tower' if h<22 else 'hall',axis,along,cross,scale(width),Y(h),Y(t),
              X(.8) if axis=='z' else Z(.8),v,grade='concept',fly=True)

    for z in (86,92,98,104):
        for h,t in ((-11,-2),(-2,7),(7,16.25)):
            arcade('x',z,30,h,t,range(-12,13,6),2.2,h+5)
    for l,r in ((80.4,90),(94,104.4)):
        bed('terrace',-15,15,l,r,16.25,16.65)
    for a,b in ((-15,-6),(-2,15)):
        bed('terrace',a,b,90,94,16.25,16.65)
    bed('rib',-6,-2,90,94,16.25,16.33)
    for z in (81,87,97,104):
        arcade('x',z,30,16.65,21.65,(-11,-5,0,5,11),1.75,19.2)
    # Two open wells, with one carriage at each landing.
    for l,r in ((80.4,90),(94,104.4)):
        bed('pavement',-15,15,l,r,21.65,22.05)
    bed('pavement',-2,2,90,94,21.65,22.05)
    for s in SIDES:
        bed('pavement',6*s,15*s,90,94,21.65,22.05)
        for h in (22.05,27.45,32.85,38.25):
            arcade('z',8*s,24,h,h+5.4,(-9,-3,3,9),2, h+2.65,0 if h==22.05 else 1)
            if h<32:
                arcade('z',14.6*s,24,h,h+5,(-9,-3,3,9),1.8,h+2.6,1)
        bed('dress',8.4*s,15*s,80.4,104.4,32.45,32.85)
        bed('dress',8.4*s,12*s,80.4,104.4,27.05,27.45)
        for l,r in ((80.4,86),(95,104.4)):
            bed('dress',12*s,15*s,l,r,27.05,27.45)
        for i in range(30):
            h = 22.05+.18*(i+1)
            bed('stair',12*s,14*s,86+.3*i,86.3+.3*i,h-.18,h,wardrobe_step=(s,i))
            if i:
                c.run('tower','x',x(13*s),Z(-86.15-.3*i),X(2),Y(22.05),Y(h-.18),Z(.3),grade='concept')
        # Gilt rails and flared, alternating robes along the inner wall.
        for j in range(4):
            z = 83.4+6*j
            for d in (-2.55,2.55):
                bed('gold',8.7*s,9*s,z+d-.12,z+d+.12,27.45,29.92)
            bed('gold',8.7*s,9*s,z-2.7,z+2.7,29.92,30.1)
            for k in range(6):
                a = z+(k-2.5)*.8
                profile = [(Z(u),Y(y)) for u,y in ((-.37,27.68),(.37,27.68),(.14,29.1),
                           (.33,29.62),(.1,29.92),(-.1,29.92),(-.33,29.62),(-.14,29.1))]
                c.mesh(('gate','spire','gold')[k%3],oriented_profile(profile,X(.36),'z',Z(-a),x(8.85*s)),robe=(s,j,k))
        bed('rib',7.15*s,7.6*s,86,99,40.55,41)
        floor = 16.65 if s<0 else 22.05
        bed('gate',2.04*s,5.96*s,90.04,93.96,floor-.32,floor,carriage_deck=s)
        for i,z in enumerate((90.2,93.8)):
            # Four falls per lift, returned across a stone beam to paired weights.
            bed('rib',0,7.6*s,z-.25,z+.25,41,41.55,fly_beam=(s,i))
            for j,a in enumerate((2.2,5.8)):
                bed('gold',(a-.07)*s,(a+.07)*s,z-.07,z+.07,floor,41,fall=(s,i,j))
            weight = 53-floor
            bed('gold',6.83*s,6.97*s,z-.07,z+.07,weight,41,return_line=(s,i))
            bed('tower',6.5*s,7.3*s,z-.43,z+.43,weight-3,weight,ballast=(s,i))
    for z in (80.8,104):
        for h in (32.85,38.25):
            arcade('x',z,15.2,h,h+5.4,(-5,0,5),1.65,h+2.7,1)
    for h in (22.05,27.45):
        for z in (80.8,104):
            arcade('x',z,15.2,h,h+5.4,(-5,0,5),1.65,h+2.7,1)
    for i in range(40):
        for k in range(31):
            profile = [(X((7.6+.8*d)*cos(pi*j/31)),Y(43.65+(7+.8*d)*sin(pi*j/31)))
                       for j,d in ((k,0),(k,1),(k+1,1),(k+1,0))]
            c.mesh('gold' if i%10 in (0,9) else 'spire',
                   oriented_profile(profile,Z(.6),'x',x(0),Z(-80.7-.6*i)),fly_shell=(i,k))


def intact(parts):
    counts = dict(wardrobe_step=60,robe=48,carriage_deck=2,fly_beam=4,fall=8,
                  return_line=4,ballast=4,fly_shell=1240)
    seen = {key:set() for key in counts}
    keys = set()
    for p in parts:
        q = p.parameters
        if q.get('fly') and q.get('keystone'):
            keys.add(q['opening_id'])
        for key in seen.keys() & q.keys():
            seen[key].add(q[key])
    return len(keys)==152 and all(len(seen[k])==n for k,n in counts.items())


def route():
    def lane(a,b,l,r,y):
        return Bounds((CENTER+min(a,b),y+12,l),(CENTER+max(a,b),y+14.1,r))
    yield lane(-.6,.6,78,101,16.65)
    for s in SIDES:
        yield lane(11*s-.53,11*s+.53,78,85,22.05)
        yield lane(0,13.6*s,83,83.8,22.05)
        yield lane(13*s-.6,13*s+.6,83.8,86,22.05)
        for i in range(30):
            yield lane(13*s-.6,13*s+.6,86+.3*i,86.3+.3*i,22.05+.18*(i+1))
        yield lane(13*s-.6,13*s+.6,95,97,27.45)
        yield lane(10*s,13.6*s,96,97,27.45)
        yield lane(10*s,11*s,81,103,27.45)
        y = 16.65 if s<0 else 22.05
        yield lane(0,4.6*s,88,89, y)
        yield lane(4*s-.6,4*s+.6,89,90,y)
        yield lane(4*s-.6,4*s+.6,90.04,93.96,y)
    yield lane(-.6,.6,83,102,22.05)


def clear(boxes):
    local = [b for b in boxes if b.high[2]>78 and b.high[1]>=28 and b.low[1]<54]
    for f in route():
        near = [b for b in local if b.high[2]>f.low[2] and b.low[2]<f.high[2]]
        if not paved_below(f,near) or any(f.intersects(b) for b in near):
            return False
    for s in SIDES:
        shaft = Bounds((CENTER+4*s-1.55,28.65 if s<0 else 34.05,90.1),(CENTER+4*s+1.55,53,93.9))
        if any(shaft.intersects(b) for b in local):
            return False
    return True
