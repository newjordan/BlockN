"""White Sea shipwrights' votive chapel and paired koch slips (imagined, m Y-up)."""
import numpy as np
from .onega import T, barrel, crown, onion, turn
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


TIERS = ((13,9,31),(9,5,24),(5,2.5,20))


def transfer(a,r,p=.075):
    """Mitred octagon crossed by eight radial needles; flush pyramidal drifts.

    Each drift's top is 40 mm wider than its toe. Only vertices on the
    bore move; lap shoulders and the mitre planes remain straight.
    """
    if not .05 <= p <= .11:
        raise ValueError('toe half width')
    y = [0,.36,.72]
    xs = [-.26,-p,p,.26]
    zs = [r-.32,r-p,r+p,r+.32]
    needle = cut_stock(xs,y,[max(.7,r-({9:4.4,5:2.9}.get(r,1.8))),*zs,a+.72],lambda i,j,k:
                       not (j and 1<=k<=3 or i==1 and k==2))
    kerb = cut_stock([-r*T,*xs,r*T],y,zs,lambda i,j,k:
                     not (not j and 1<=i<=3 or i==2 and k==1))
    v = kerb.vertices
    edge = np.isclose(abs(v[:,0]),r*T)
    v[edge,0] *= v[edge,2]/r
    for role,m in [('needle',needle),('kerb',kerb),('drift',block(-p,p,0,.72,r-p,r+p))]:
        v = m.vertices
        bore = np.isclose(abs(v[:,0]),p)&np.isclose(abs(v[:,2]-r),p)
        for k,c in [(0,0),(2,r)]:
            v[bore,k] += np.sign(v[bore,k]-c)*v[bore,1]/36
        yield role,m


def slip():
    """Hollow plank shell with raised ends; open frames on the adjoining ways."""
    for s in (-1,1):
        yield 'runner',block(s*1.4-.15,s*1.4+.15,0,.38,-17,17)
    yield 'keel',block(-.22,.22,.63,.96,-15,15)
    for j in range(40):
        z = .75*(j+_W)-15
        yield 'sleeper',block(-3,3,.38,.63,z.min(),z.min()+.34)
        for s in (-1,1):
            for k in range(12):
                t = (k+_V)/12
                x = (.14+3.4*(1-(z/15)**2)*(2*t-t*t))
                y = .96+t*(3.4+2.3*(z/15)**4)
                yield ('bark' if k%3 else 'shake'),solid(np.column_stack((s*x+.12*(_U-.5),y,z)))
                if j%2==0:
                    u = .75*j-15+.2*_W
                    w = .14+3.4*(1-(u/15)**2)*(2*t-t*t)
                    yield 'rib',solid(np.column_stack((s*(w-.16)+.2*(_U-.5),
                                                       .96+t*(3.4+2.3*(u/15)**4),u)))


def members():
    yield 'lake',block(-52,52,-2,-1,-50,50)
    for k in range(160):
        x = .34*(k-80)
        yield 'board',block(x,x+.34,-.25,0,-21,21)
        if not k%8:
            yield 'runner',block(x,x+.34,-.58,-.25,-21,21)
            for z in range(-20,21,4):
                yield 'pile',block(x,x+.34,-2,-.58,z,z+.34)
    for s in (-1,1):
        for role,m in slip():
            yield role,m.apply_translation([21*s,0,0])
    # Scaled votive hulls suspended below the first ring.
    for i in (1,3,5,7):
        for role,m in slip():
            if role in ('runner','sleeper'):
                continue
            m.apply_scale(.31)
            yield role,turn(turn(m,2).apply_translation([0,4,7]),i)
        for x in (-2,2):
            yield 'chain',turn(block(x-.04,x+.04,4.22,13.12,6.96,7.04),i)
    base = 0
    for a,r,n in TIERS:
        h = base+.4*n
        for j in range(n):
            yield from crown(a,base+.4*j,not base and j<11)
        for i in range(8):
            def place(parts,y,z=0):
                for role,m in parts:
                    yield role,turn(m.apply_translation([0,y,z]),i)
            yield from place(transfer(a,r),h)
            yield 'mast',turn(block(-.26,.26,base,h,r-.29,r+.29),i)
            for k in range(22):
                z = r+.32+(a+.72-r-.32)*(k+_W)/22
                yield 'deck',turn(solid(np.column_stack(((2*_U-1)*T*z,h+.72+.18*_V,z))),i)
            if a>5:
                yield from place(barrel(a),h+.9)
                yield from place(onion(3 if a==13 else 2.25),h+4.34,a)
            elif not i%2:
                yield from place(onion(1.58),h+.9,a)
        # Eight inboard piers land on this inward projecting floor band.
        inner = {13:5,9:2.5,5:0}[a]
        for i in range(8):
            z = max(.1,inner-.4)+(r-.32-max(.1,inner-.4))*_W
            yield 'floor',turn(solid(np.column_stack(((2*_U-1)*T*z,h+.72+.18*_V,z))),i)
            z = r-.32+.64*_W
            yield 'seat',turn(solid(np.column_stack(((2*_U-1)*T*z,h+.72+.18*_V,z))),i)
        base = h+.9
    for j in range(16):
        yield from crown(2.5,base+.4*j)
    for role,m in onion(4.4):
        yield role,m.apply_translation([0,base+6.4,0])
