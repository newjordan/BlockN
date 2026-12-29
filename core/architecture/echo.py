"""Echo palace: opposing stair gradients flank a resonant orchestral shell."""
from math import cos, sin, pi
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile, sector_mesh
from .hesperides import CENTER


SIDES = (-1, 1)


def music(c, X, Y, Z):
    def x(a):
        return X(CENTER+a)

    def bed(role,a,b,l,r,h,t,**tags):
        c.slab(role,x(min(a,b)),x(max(a,b)),Z(-r),Z(-l),Y(h),Y(t),**tags)

    def screen(axis,a,z,w,h,t,ports,r):
        transverse = axis=='x'
        scale = X if transverse else Z
        v = Voids(Y(h))
        radius = min(scale(r), (Y(t)-Y(h))*.38)
        for j,u in enumerate(ports):
            v.arch(scale(u if transverse else -u),radius,Y(h),Y(t)-radius-.65,.28,
                   f'echo:{axis}:{a}:{z}:{h}:{j}','rib')
        along,cross,d = (x(a),Z(-z),Z(.8)) if transverse else (Z(-z),x(a),X(.8))
        c.run('hall' if h>=22 else 'tower',axis,along,cross,scale(w),Y(h),Y(t),d,v,
              grade='concept',echo=True)

    # A low sounding chamber under the dais, reached from both side aisles.
    bed('pavement',-10,10,150.4,191.4,21.65,22.05)
    bed('pavement',-10,10,156,191.4,14.45,14.85)
    for z in range(151,192,5):
        screen('x',0,z,36,-11,0,range(-15,16,5),1.8)
        if z==151:
            for s in SIDES:
                screen('x',11*s,z,14,0,21.65,(-4,0,4),1.45)
            screen('x',0,z,8,0,21.65,[0],3.35)
            continue
        screen('x',0,z,36,0,14.45,range(-15,16,5),1.8)
        screen('x',0,z,20,14.85,21.65,range(-8,9,4),1.46)
    # Alternating ceramic resonators, necks opening into the lower nave.
    for s in SIDES:
        for i in range(30):
            z=157+i
            for j,(r,R,h,t) in enumerate(((.22,.44,14.85,15.35),(.44,.15,15.35,15.82),(.15,.15,15.82,16.14))):
                c.mesh('gold' if j==2 else 'gate',sector_mesh(x(s*4),Z(-z),X(r-.06),X(r),0,2*pi,
                       Y(h),Y(t),X(R-.06),X(R),segments=12),vessel=(s,i,j))
        bed('pavement',10*s,18*s,150.4,156,21.65,22.05)
        for a,n,direction in ((10,40,-1),(14,30,1)):
            for i in range(n):
                z=156+.3*i
                h=22.05+direction*.18*(i+1)
                bed('stair',a*s,(a+4)*s,z,z+.3,h-.36,h,echo_step=(s,a,i))
                for u in (a+.25,a+3.75):
                    c.run('tower','x',x(s*u),Z(-z-.15),X(.5),Y(14.45),Y(h-.36),Z(.3),grade='concept')
            h=22.05+direction*.18*n
            bed('pavement',a*s,(a+4)*s,156+.3*n,191.4,h-.4,h)
        # Open arches carry the upper passage over the lower return.
        for z in range(166,192,5):
            screen('x',16*s,z,4,14.45,27.05,[0],1.25)
        for z in (186,191):
            screen("x",12*s,z,4,14.85,27.05,[0],1.25)
        bed('pavement',10*s,14*s,185.6,191.4,27.05,27.45)
        for u in (14,18):
            bed('dress',(u-.14)*s,(u+.14)*s,165,185.6,27.45,28.35)
        for h,t in ((22.05,27.05),(27.45,33),(33,37)):
            screen('z',9.6*s,171,40,h,t,range(-17,19,5),1.44)
        bed('cornice',9.2*s,10*s,151,191,27.05,27.45)
    # A stepped semicircle of ashlar desks below a polychrome barrel.
    for tier in range(6):
        for j in range(24):
            for course in range(tier+1):
                h=22.05+.18*course
                c.mesh('cornice' if course==tier else 'rib',sector_mesh(x(0),Z(-176),X(2+tier),X(3+tier),
                       -pi*(j+1)/24,-pi*j/24,Y(h),Y(h+.18)),orchestra=(tier,j,course))
    for z in (151,191):
        screen('x',0,z,18.4,22.05,27.05,(-6,-3,0,3,6),1.1)
        screen('x',0,z,18.4,27.05,37,(-6,-3,0,3,6),1.1)
    for i in range(50):
        for k in range(31):
            profile=[(X((9.2+.8*d)*cos(pi*j/31)),Y(37+(6+.7*d)*sin(pi*j/31)))
                     for j,d in ((k,0),(k,1),(k+1,1),(k+1,0))]
            role='gold' if k==15 else 'rib' if i%6==0 else 'web'
            c.mesh(role,oriented_profile(profile,Z(.8),'x',x(0),Z(-151.4-.8*i)),echo_shell=(i,k))
    # Two orders of openings: supporting arcade and a pierced music screen.
    for z in (186,188.5):
        screen('x',0,z,18.4,22.05,27.05,(-6,-3,0,3,6),1.1)
    bed('pavement',-9.2,9.2,185.6,190.6,27.05,27.45)
    screen('x',0,186,18.4,27.45,32,range(-8,9,2),.64)
    for i in range(3):
        bed('framing',-8.6,8.6,189.4,190.6,27.45+i*.55/3,27.45+(i+1)*.55/3)
    for bank in range(-3,4):
        for i in range(-4,5):
            a=bank*2.4+i*.25
            top=38-abs(bank)*1.6-abs(i)*.62
            joints=[28.9+j*(top-29.06)/4 for j in range(5)]
            sections=[(.033,.117,28,28.9)]
            sections.extend((.117,.117,h,t) for h,t in zip(joints,joints[1:]))
            sections.append((.13,.13,top-.16,top))
            for j,(r,R,h,t) in enumerate(sections):
                c.mesh('gold' if j in (0,5) or bank%2==0 else 'tracery',sector_mesh(x(a),Z(-190),X(r-.02),X(r),
                       0,2*pi,Y(h),Y(t),X(R-.02),X(R),segments=10),pipe_rank=(bank,i,j))


def intact(parts):
    counts=dict(vessel=180,echo_step=140,orchestra=504,echo_shell=1550,pipe_rank=378)
    seen={k:set() for k in counts}
    keys=set()
    for p in parts:
        q=p.parameters
        if q.get('echo') and q.get('keystone'):
            keys.add(q['opening_id'])
        for k in q.keys() & seen.keys():
            seen[k].add(q[k])
    return len(keys)==269 and all(len(seen[k])==n for k,n in counts.items())


def route():
    def lane(a,b,l,r,h):
        return Bounds((CENTER+min(a,b),12+h,l),(CENTER+max(a,b),14.1+h,r))
    for s in SIDES:
        yield lane(15*s-.5,15*s+.5,149,154,22.05)
        for a,n,d in ((12,40,-1),(16,30,1)):
            yield lane(a*s-.5,a*s+.5,153,156,22.05)
            for i in range(n):
                yield lane(a*s-.5,a*s+.5,156+.3*i,156+.3*(i+1),22.05+d*.18*(i+1))
            h=22.05+d*.18*n
            yield lane(a*s-.5,a*s+.5,156+.3*n,189,h)
            yield lane(0,a*s,188,189,h)
    yield lane(-16,16,153,154,22.05)
    yield lane(-.5,.5,153,177,22.05)
    yield lane(-.5,.5,157,189,14.85)


def clear(boxes, paths=None, *, minimum=26):
    from collections import defaultdict
    from math import floor

    def cells(b):
        for i in range(floor(b.low[0]/3),floor(b.high[0]/3)+1):
            for j in range(floor(b.low[2]/3),floor(b.high[2]/3)+1):
                yield i,j

    grid = defaultdict(list)
    for b in boxes:
        if b.high[2]>148 and b.high[1]>minimum and b.low[1]<42:
            for cell in cells(b):
                grid[cell].append(b)
    for f in route() if paths is None else paths:
        near = [b for cell in cells(f) for b in grid[cell] if b.overlap(f,1)>0 or abs(b.high[1]-f.low[1])<1e-5]
        if any(f.intersects(b) for b in near) or not paved_below(f,near):
            return False
    return True
