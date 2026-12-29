"""Bergkristall: opposing flights to a ridge conservatory and a dripstone opera cave."""
from math import pi, sin, cos
from .historic import Voids, oriented_profile
from .hesperides import CENTER
from .grammar import Bounds
from .echo import clear as passage


SIDES = (-1, 1)


def crystal(c, X, Y, Z):
    def x(a):
        return X(CENTER+a)

    def bed(role,a,b,l,r,h,t,**tags):
        c.slab(role,x(min(a,b)),x(max(a,b)),Z(-r),Z(-l),Y(h),Y(t),**tags)

    def arcade(axis,a,z,w,h,t,n,r):
        along,cross,f,d = (x(a),Z(-z),X,Z(.8)) if axis=='x' else (Z(-z),x(a),Z,X(.8))
        v = Voids(Y(h))
        for i in range(n):
            v.arch(f((i-(n-1)/2)*w/n),f(r),Y(h),Y(t)-f(r)-.69,.29,
                   f'crystal:{axis}:{a}:{z}:{h}:{i}','rib')
        c.run('tower' if h<0 else 'hall',axis,along,cross,f(w),Y(h),Y(t),d,v,
              grade='concept',crystal=True)

    # An uninterrupted lower pavement runs out past the back of the fly gallery.
    for z in range(253,296,3):
        arcade('x',0,z,28,-11,3.29,7,1.46)
    bed('pavement',-10,10,252,296,3.29,3.69)
    for s in SIDES:
        bed('pavement',10*s,14*s,252,291.6,3.29,3.69)
        bed('pavement',10*s,14*s,292,296,3.29,3.69)
    bed('pavement',-14,14,252,256,14.09,14.49)
    for z in (252.4,255.6):
        arcade('x',0,z,28,3.69,14.09,7,1.45)
    for j in range(3):
        l = 256+12*j
        h = 14.49+3.6*j
        bed('pavement',-6.8,6.8,l,l+12,h-.4,h)
        for s in SIDES:
            arcade('z',6.4*s,l+6,12,3.69,h-.4,3,1.51)
            arcade('z',6.4*s,l+6,12,h,h+5,3,1.45)
            # The inner ascent breaks onto the next floor at a full-width landing.
            for direction,a,b in ((1,6.8,10),(-1,10,14)):
                start = 14.49+direction*j*3.6
                n = 20 if direction<0 or j<2 else 0
                for i in range(n+1):
                    z = l if not i else l+4+.4*(i-1)
                    end = z+.4 if i else l+(4 if n else 12)
                    y = start+direction*i*.18
                    tag = {'split_rise':(s,j,direction,i)} if i else {}
                    bed('stair' if i else 'pavement',a*s,b*s,z,end,max(3.69,y-.4) if z<291.6 else y-.4,y,**tag)
                    bed('dress',(b-.3)*s,b*s,z,end,y,y+.85)
                    if y-.4>3.69:
                        for u in (a+.2,b-.2):
                            c.run('tower','z',Z(-(z+end)/2),x(s*u),Z(end-z),Y(3.69),Y(y-.4),X(.4),grade='concept')
            for z in (l+4,l+8):
                u = x(s*3.55)
                c.lathe('gate',u,Z(-z),[(Y(h+t),X(r)) for t,r in ((0,.68),(.94,1),(1.14,1.08))])
                c.drum('dress',u,Z(-z),Y(h+1.14),Y(h+2.3),X(.19))
                c.lathe('myrtle',u,Z(-z),[(Y(h+t),X(r)) for t,r in ((2.3,.6),(2.94,1.16),(3.6,1.02),(4.32,.32))])
                for k in range(12):
                    angle = k*pi/6
                    c.drum('citrus',u+X(1.17*cos(angle)),Z(-z+1.17*sin(angle)),Y(h+2.9),Y(h+3.18),
                           X(.16),sides=8,orange=(s,j,z,k))
        # One shell bears on the arcade crowns, the other admits light above the trees.
        for i in range(12):
            for k in range(21):
                for glass in (False,True):
                    profile = [(X((6+d*(.16 if glass else .4))*cos(m*pi/21)),
                                Y(h+(5 if glass else -4.4)+(4+d*(.16 if glass else 4.4/cos(pi/42)-4))*sin(m*pi/21)))
                               for m,d in ((k,0),(k,1),(k+1,1),(k+1,0))]
                    role = ('gold' if i%4==0 or k==10 else 'pane') if glass else ('rib' if i%4==0 else 'lapis')
                    c.mesh(role,oriented_profile(profile,Z(1),'x',x(0),Z(-l-i-.5)),
                           crystal_shell=(j,i,k,glass))
            for a in range(-5,6):
                t = h-4.4+4*(1-(a/6)**2)**.5+.08
                depth = .55+((i*7+a*a+3*j)%11)*.12
                c.drum('serpent' if a%2 else 'dress',x(a),Z(-l-i-.5),Y(t-depth),Y(t),X(.04),X(.36),
                       dripstone=(j,i,a))
        # Close the break between successive terraces, leaving the stair landings open.
        if j:
            c.run('hall','x',x(0),Z(-l+.4),X(12),Y(h-3.6),Y(h),Z(.8),grade='concept')
    # Raked benches flank a centre aisle. The last bay opens onto a stepped shell stage.
    for i in range(10):
        z = 259+1.5*i
        for s in SIDES:
            for k in range(10-i):
                bed('terrace',s,4.8*s,z,z+1.5,3.69+.18*k,3.87+.18*k)
            y = 3.69+(10-i)*.18
            bed('gate',s,4.8*s,z+.25,z+.83,y,y+.44,loge=(i,s))
            bed('gold',s,4.8*s,z+.22,z+.38,y+.44,y+.86)
    for i in range(4):
        bed('rib',-5,5,278+i*.38,290,3.69+i*.18,3.87+i*.18)
    for i in range(7):
        arcade('x',0,289.6-i*.62,10,4.41,15.2-i*.48,1,4.35-i*.25)


def intact(parts):
    counts = dict(split_rise=200,orange=144,crystal_shell=1512,dripstone=396,loge=20)
    seen = {k:set() for k in counts}
    keys = set()
    for p in parts:
        q = p.parameters
        if q.get('crystal') and q.get('keystone'):
            keys.add(q['opening_id'])
        for k in q.keys() & seen.keys():
            seen[k].add(q[k])
    return len(keys)==162 and all(len(seen[k])==n for k,n in counts.items())


def route():
    def lane(a,b,l,r,h):
        return Bounds((CENTER+min(a,b),12+h,l),(CENTER+max(a,b),14.1+h,r))
    yield lane(-.5,.5,249,267,14.49)
    yield lane(-12,12,253,254,14.49)
    for s in SIDES:
        for d,a,n in ((1,8,2),(-1,12,3)):
            for j in range(n):
                l = 256+12*j
                h = 14.49+d*j*3.6
                yield lane(a*s-.5,a*s+.5,l if j else 253,l+4,h)
                for i in range(20):
                    yield lane(a*s-.5,a*s+.5,l+4+.4*i,l+4.4+.4*i,h+d*(i+1)*.18)
            if d<0:
                yield lane(a*s-.5,a*s+.5,292,295,3.69)
            else:
                yield lane(a*s-.5,a*s+.5,280,291,21.69)
        yield lane(5.1*s,5.9*s,258,295,3.69)
    for j in range(3):
        l = 256+12*j
        yield lane(-8,8,l+1.5,l+2.5,14.49+j*3.6)
        yield lane(-.5,.5,l+2,l+11,14.49+j*3.6)
    yield lane(-12,12,294,295,3.69)
    yield lane(-5.8,5.8,275,276,3.69)
    yield lane(-.5,.5,257,278,3.69)
    for i in range(4):
        yield lane(-.5,.5,278+i*.38,278.38+i*.38,3.87+i*.18)
    yield lane(-.5,.5,279.52,289,4.41)


def clear(boxes):
    return passage(boxes,route(),minimum=15)
