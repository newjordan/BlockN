"""Yoshimizu-inspired mountain court. Four stages, paired processional stairs (m, Y up)."""
from .hakusan import across
from .kigumi import block, mitesaki, sori, wedged_bent

PITCH = 3/8


def incline(mesh):
    mesh.vertices[:,1] += PITCH*mesh.vertices[:,2]
    return mesh


def scarf():
    """Hooked table cut from opposite faces; drive the lozenge across the slope."""
    left = [(6.6,-.16),(6.6,-.56),(7.1,-.56),(7.24,-.36),(7.58,-.36),
            (7.58,-.58),(7.74,-.58)]
    right = [(16-z,-1.16-y) for z,y in reversed(left)]
    bottom, top = (8,-.82), (8,-.34)
    heel = [(0,-.16),*left,bottom,*right,(0,-1)]
    toe = [(16,-.16),*left,top,*right,(16,-1)]
    yield 'heel',incline(across(heel,.42))
    yield 'toe',incline(across(toe,.42))
    yield 'drift',incline(across([left[-1],bottom,right[0],top],.76))


def stair():
    for x in (-1.6,0,1.6):
        for role,m in scarf():
            yield role,m.apply_translation([x,0,0])
    for i in range(32):
        h = (i+1)*.1875
        yield 'tread',across([(0,h),(.5,h),(.5,h-.16),(0,h-.3475)],4).apply_translation([0,0,i*.5])
    for s in (-1,1):
        x = s*2.1
        for z in range(16):
            yield 'picket',incline(block(x-.1,x+.1,-.38,1.1,z+.15,z+.35))
        for y in (-.54,1.1):
            yield 'rail',incline(block(x-.14,x+.14,y,y+.16,0,16))
    for z in (.4,4,12,15.6):
        yield 'capbeam',incline(block(-2.3,2.3,-1.44,-1,z-.24,z+.24))
        for x in (-1.6,1.6):
            m = block(x-.21,x+.21,-6,-1.44,z-.21,z+.21)
            v = m.vertices
            v[v[:,1]>-2,1] += PITCH*v[v[:,1]>-2,2]
            yield 'pier',m


def gallery(level):
    a = 15+3*level
    for i in range(64):
        yield 'board',block(-a-1,a+1,-.16,0,-8+i/4,-7.75+i/4)
    for x in range(-a,a+1,3):
        yield 'joist',block(x-.24,x+.24,-.7,-.16,-8,8)
        for z in (-6,-3,0,3,6):
            yield 'pile',block(x-.31,x+.31,-8,-.7,z-.31,z+.31)
        for y in (-6,-3):
            yield 'girt',block(x-.14,x+.14,y,y+.26,-7,7)
    for z in (-6,0,6):
        yield 'nuki',block(-a-1,a+1,-4.6,-4.2,z-.14,z+.14)
    for k in (0,1):
        w,b,h = a-3*k,6-3*k,7*k
        for s in (-1,1):
            z = s*b
            yield 'plate',block(-w-1,w+1,h+6.8,h+7,z-.28,z+.28)
            for x in range(-w,w+1,3):
                if not k and abs(x)==9:
                    yield "lintel",block(x-3,x+3,4.6,5,z-.2,z+.2)
                    yield from mitesaki(x,5,z,s)
                    continue
                yield 'post',block(x-.24,x+.24,0,h+5,z-.24,z+.24)
                yield from mitesaki(x,h+5,z,s)
            for x in range(-w,w):
                if not k and (6<=abs(x+.5)<=12 or abs(x+.5)<3):
                    continue
                yield 'paper',block(x,x+1,h,h+5,z-.05,z+.05)
                for j in range(3):
                    u = x+j/3
                    yield 'renji',block(u,u+.045,h,h+5,z-.1,z+.1)
            for j in range(-b,b):
                yield 'panel',block(s*w-.1,s*w+.1,h,h+5,j,j+1)
        for x in range(-w,w+1,3):
            yield 'tie',block(x-.16,x+.16,h+7,h+7.32,-b,b)
            if k:
                yield 'king',block(x-.13,x+.13,14.32,19.32,-.13,.13)
        yield from sori(w+3,b+3,5.95 if k else 5.6,5 if k else 3, h+7.32,rows=11)
    yield 'ridge',block(-a+5,a-5,19.32,20,-.28,.28)
    for x in (-4.5,4.5):
        for role,m in wedged_bent(2.8,0,0,7):
            yield role,m.apply_translation([x,0,0])
    for i in range(4):
        yield 'dais',block(-3+i*.28,3-i*.28,.2*i,.2*i+.2,-2+i*.28,2-i*.28)


def members():
    for i in range(4):
        z,y = 32*i-48,6*i
        yield 'rock',block(-17-3*i,17+3*i,-11,y-8,z-8,z+8)
        for role,m in gallery(i):
            yield role,m.apply_translation([0,y,z])
        if i<3:
            yield 'rock',block(-14,14,-11,y-6,z+8,z+24)
            for x in (-9,9):
                for role,m in stair():
                    yield role,m.apply_translation([x,y,z+8])
