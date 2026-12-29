"""Tenjin river court — speculative triple-hull festival stages. Y up, metres."""
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock


def coupling(draw=0):
    """Twin outboard tusks driven from the stern; draw positive to withdraw."""
    if not 0 <= draw <= 1:
        raise ValueError('draw outside stroke')
    beam = cut_stock([-7,-6.65,-6.4,6.4,6.65,7],[-.26,-.14,.14,.26],[-.24,.24],
                     lambda i,j,k: j!=1 or i not in (1,3))
    v = beam.vertices
    for s in (-1,1):
        v[v[:,0]==s*6.65,0] -= s*.16*v[v[:,0]==s*6.65,2]
    yield 'crossbeam',beam
    for s in (-1,1):
        stand = cut_stock([-.4,.4],[-.65,-.26,.26,.65],[-.68,-.24,.24,.68],
                          lambda i,j,k: j!=1 or k!=1)
        yield 'chock',stand.apply_translation([6*s,0,0])
        key = block(6.4,6.65,-.14,.14,-.6,.6)
        p = key.vertices
        p[p[:,0]>6.4,0] -= .16*p[p[:,0]>6.4,2]
        if s<0:
            p[:,0] *= -1
            key.invert()
        yield 'tusk',key.apply_translation([0,0,-draw])


def flotilla():
    for x in (-6,0,6):
        # Rockered plank shells; the flat middle carries eleven coupling frames.
        for j in range(-15,15):
            for i in range(-6,6):
                plank = block(i*.22,(i+1)*.22,-2.65,-2.44,j,j+1)
                u,h,z = plank.vertices.T
                t = ((abs(z)-11).clip(0)/4)**2
                h[:] += 2.8*t
                u[:] = x+u*(1-.88*t)
                yield 'keel',plank
            for s in (-1,1):
                for i in range(8):
                    plank = block(-.09,.09,-2.44+i*.22375,-2.44+(i+1)*.22375,j,j+1)
                    u,h,z = plank.vertices.T
                    t = ((abs(z)-11).clip(0)/4)**2
                    u[:] = x+(u+s*(1.23+.14*(h+2.44)))*(1-.88*t)
                    h[:] += 2.8*t
                    yield 'gold' if i==7 else 'hull',plank
        for z in range(-10,11,2):
            yield 'rib',block(x-1,x+1,-2.44,(-.85 if x else -.65),z-.15,z+.15)
        yield 'sill',block(x-.65,x+.65,-.65,-.26,-11,11) if not x else block(x-.75,x+.75,-.85,-.65,-11,11)
    for z in range(-10,11,2):
        for role,m in coupling():
            yield role,m.apply_translation([0,0,z])
        yield 'joist',block(-5.6,5.6,.26,.65,z-.23,z+.23)
    for j in range(88):
        yield 'board',block(-7,7,.65,.9,j/4-11,(j+1)/4-11)


def canopy(y,w,d):
    """Curved gables with upswept verges over exposed fan rafters."""
    for s in (-1,1):
        for i in range(14):
            for j in range(46):
                m = block(i/14,(i+1)/14,0,.16,j/23-1,(j+1)/23-1)
                u,h,z = m.vertices.T
                h[:] += y+4*(1-u)**1.7+1.1*z**6
                u[:] *= s*w
                z[:] *= d
                if s<0:
                    m.invert()
                yield ('gold' if j in (0,45) else 'kawara'),m
        for j in range(-22,23):
            q = j/23
            def at(t):
                return s*w*t,y-.14+4*(1-t)**1.7+1.1*q**6,d*q
            for i in range(7):
                yield 'rafter',rod(at(i/7),at((i+1)/7),.115)
        for j in range(2):
            yield 'shachi',rod((0,y+5+j,s*(d+j*.6)),(0,y+6+j,s*(d+.6+j*.6)),.28)


def stage(levels):
    yield from flotilla()
    for n in range(levels):
        a,b,y = 5-n,6-n,.9+n*7.22
        for x in (-a,a):
            for z in range(-b,b+1,2):
                yield 'hashira',block(x-.25,x+.25,y,y+5.4,z-.25,z+.25)
                for i in range(4):
                    r = .35+.18*i
                    yield 'masu',block(x-r,x+r,y+5.4+.23*i,y+5.63+.23*i,z-.31,z+.31)
            yield 'nuki',block(x-.32,x+.32,y+6.32,y+6.7,-b-.6,b+.6)
            for j in range(2*b):
                yield 'lamp',rod((x,y+4,-b+j+.5),(x,y+5.4,-b+j+.5),.36)
                yield 'cord',rod((x,y+5.4,-b+j+.5),(x,y+6.32,-b+j+.5),.035)
        for z in range(-b,b+1,2):
            yield 'tie',block(-a-.5,a+.5,y+6.7,y+7,z-.18,z+.18)
        if n+1<levels:
            yield 'board',block(-a,a,y+7,y+7.22,-b,b)
            for s in (-1,1):
                for j in range(-24,24):
                    for i in range(6):
                        m = block(i/6,(i+1)/6,0,.14,j/24,(j+1)/24)
                        u,h,z = m.vertices.T
                        h[:] += y+7-1.6*u+.72*z**6
                        u[:] = s*(a+2.6*u)
                        z[:] *= b+1
                        if s<0: m.invert()
                        yield 'kawara',m
        else:
            for z in range(-b,b+1,2):
                yield "king",block(-.19,.19,y+7,y+10.3,z-.18,z+.18)
            yield "ridge",block(-.2,.2,y+10.3,y+10.66,-b-2,b+2)
            yield from canopy(y+6.7,a+2.3,b+2)
    # A graded wall of festival lanterns at each bow, central passage left open.
    for s in (-1,1):
        z = s*9.6
        for j in range(-8,9):
            x = j*.74
            count = 13-abs(j)
            yield 'pole',rod((x,.9,z),(x,2+count,z),.08)
            for i in range(3 if abs(j)<2 else 0,count):
                yield 'lamp' if (i+abs(j))%4 else 'cream',rod((x,1.1+i,z+s*.32),(x,1.94+i,z+s*.32),.32)
            yield 'gold',rod((x,2+count,z),(x,2.42+count,z),.16)


def members():
    for i in range(-3,4):
        for role,m in stage(4-abs(i)):
            yield role,m.apply_translation([19*i,0,7*abs(i)])
