"""Mandalay-inspired Lion Throne court. Open teak pyatthat study, Y up in metres."""
import numpy as np
from .garan import place, slope
from .kigumi import block, solid, _U, _V, _W, sori, wedged_bent


def cradle(foot, seat):
    """Three bored laminations: two fork cheeks clasp a radial hammer arm."""
    yield 'shaft', block(-.36,.36,foot,seat,-.36,.36)
    for role,a,b,d in [('fork',-.36,-.14,.36), ('hammer',-.14,.14,2), ('fork',.14,.36,.36)]:
        for lo,hi in [(0,.25),(.39,.64)]:
            yield role, block(a,b,seat+lo,seat+hi,-d,d)
        for lo,hi in [(-d,-.07),(.07,d)]:
            yield role, block(a,b,seat+.25,seat+.39,lo,hi)
    yield 'pin', block(-.52,.52,seat+.25,seat+.39,-.07,.07)


def face(r,y):
    outer, inner = r+2, max(.4,r-1.6)
    for x in range(-r+2,r,2):
        yield from place(cradle(y-(9 if r==14 else 3.06),y-.64),x,-r)
    # Fan of teak shingles and underside spars; gilded sawtooth crest at the drip.
    n = outer*6
    for i in range(n):
        u = (i+_U)*2/n-1
        for row in range(10):
            t = (row+_W)/10
            radius = outer+(inner-outer)*t
            h = y+.18+2.28*t
            yield 'shingle', solid(np.column_stack((u*radius,h+.1*_V,-radius)))
            if not row and i%2==0:
                v = (i+.35+.3*_U)*2/n-1
                depth = outer+(inner-outer)*_W
                yield 'spar', solid(np.column_stack((v*depth,y+2.28*_W+.18*_V,-depth)))
        height = .52+.33*(i%2)+2.2*abs((2*i+1)/n-1)**14
        x = (i+.5)/3-outer
        yield 'flame', solid(np.column_stack((x+(_U-.5)*(.32-.29*_V),y+height*_V,-outer-.14+.14*_W-.26*_V)))
    yield 'gilt', block(-outer,outer,y-.24,y,-outer-.14,-outer)
    yield 'lintel', block(-r,r,y,y+.38,-r-.32,-r+.32)
    if r>2:
        for i in range(-r+3,r-2):
            yield 'grille', block(i-.08,i+.08,y+2.46,y+4,-inner-.13,-inner+.1)
        yield 'gilt', block(-inner,inner,y+2.38,y+2.64,-inner-.13,-inner+.1)
        yield 'gilt', block(-inner,inner,y+3.8,y+4,-inner-.13,-inner+.1)


def tower():
    for level,r in enumerate(range(14,0,-2)):
        y = 12+level*4
        for turn in range(4):
            yield from place(face(r,y),0,0,turn)
        # Cross girders carry the inset square of posts on the next tier.
        for z in range(-r+2,r,2):
            yield 'transfer', block(-r,r,y+.38,y+.94,z-.36,z+.36)
    yield 'spire', block(-.4,.4,36.94,45,-.4,.4)
    for i in range(13):
        d = 1.6-.115*i
        yield 'hti', block(-d,d,38.6+.48*i,38.8+.48*i,-d,d)


def audience():
    for x in range(-12,13,3):
        yield from place(wedged_bent(7,0,3,10),x,0,1)
        if abs(x)<=6:
            yield 'king', block(x-.16,x+.16,9.61,14.2,-.16,.16)
    yield from sori(15,9,8.8,4.4,10,12)
    yield 'gilt', block(-6.4,6.4,14.2,14.8,-.2,.2)
    for s in (-1,1):
        for i in range(80):
            x = -12+i*.3
            yield 'screen', block(x,x+.11,3,9.35,s*7-.09,s*7+.09)
        for i in range(12):
            for j in range(4):
                z = s*(1.8+j*1.24)
                yield 'mat', block(-12+i*2,-10.12+i*2,3,3.08,z-.54,z+.54)


def members():
    for i in range(6):
        yield 'plinth', block(-47+i*.2,47-i*.2,.45*i,.45*i+.45,-17+i*.2,17-i*.2)
    for i in range(368):
        yield 'board', block(-46+i*.25,-45.75+i*.25,2.7,3,-16,16)
    for i in range(18):
        yield 'tread', block(-6,6,0,(i+1)/6,-51.02+i*.39,-50.63+i*.39)
    yield from approach()
    yield from tower()
    for s in (-1,1):
        yield from place(audience(),31*s,0)
    for i in range(8):
        d = 5-.38*i
        yield 'dais', block(-d,d,3+i*.24,3.24+i*.24,3-d,3+d)
    for i in range(-14,15):
        x = .32*i
        yield 'halo', block(x-.14,x+.14,4.92 if abs(i)<8 else 3+max(0,1+int((5-abs(x))/.38))*.24,10-.2*abs(i),4,4.25)
    yield 'throne', block(-1.7,1.7,4.92,5.66,1.5,4)
    for s in (-1,1):
        yield 'gilt', block(s*1.55-.15,s*1.55+.15,5.66,6.55,1.5,4)


def fan():
    """One comb capital; three through-bored blades spread past the jaws."""
    from .woolhall import cut_stock
    edges = [-.56,-.4,-.24,-.08,.08,.24,.4,.56]
    levels = [0,.28,.52,.68,.92]
    yield 'comb', cut_stock(edges,levels,[-.48,-.08,.08,.48],
                            lambda i,j,k: j==0 or (i%2==0 and (j,k)!=(2,1)))
    for s in (-1,0,1):
        arm = cut_stock([s*.32-.08,s*.32+.08],levels[1:],[-2.4,-.48,-.08,.08,.48,2.4],
                        lambda i,j,k:(j,k)!=(1,2))
        v = arm.vertices
        v[:,0] += s*.48*np.maximum(0,abs(v[:,2])-.48)
        yield 'blade',arm
    yield 'drift', block(-.75,.75,.52,.68,-.08,.08)


def gateway():
    """Three nested gable halls above the processional bridge, local deck Y=3."""
    for n in range(3):
        w,d = 20-4*n, 8-2*n
        foot = 3 if not n else 10+4*(n-1)+1.6
        seat = 10+4*n
        for x in range(-w,w+1,4):
            for s in (-1,1):
                z = s*d
                yield 'teak',block(x-.5,x+.5,foot,seat,z-.5,z+.5)
                for role,m in fan():
                    yield role,m.apply_translation([x,seat,z])
                for j in range(4):
                    y = seat-.26-j*.22
                    yield 'lotus',block(x-.72+.06*j,x+.72-.06*j,y,y+.14,z-.6,z+.6)
                if x<w:
                    for i in range(15):
                        u = x+.6+i*.2
                        yield 'pendant',block(u-.07,u+.07,seat-.8-.5*np.cos(i*np.pi/7),seat,z-.1,z+.1)
            yield 'bent',block(x-.34,x+.34,seat+1.22,seat+1.6,-d-2.4,d+2.4)
        for s in (-1,1):
            for t in (-2,0,2):
                z = s*d+t
                if z==0 and s<0:
                    continue
                yield 'plate',block(-w-2,w+2,seat+.92,seat+1.22,z-.2,z+.2)
            # Inset next storey stands within the opening in each skirt.
            for i in range(-2*w-4,2*w+4):
                x = i*.5
                inner = d-1.4 if n<2 and abs(x+.25)<w-3 else 0
                def h(r):
                    return seat+1.62+.62*(d+2-r)
                yield 'principal',slope('spar',x,x+.13,inner,d+2,
                                         lambda u,r:h(r),.17)[1].apply_scale([1,1,s])
                for j in range(14):
                    step = (d+2-inner)/14
                    r = inner+j*step
                    _,m = slope('tile',x,x+.5,r,r+step,lambda u,r:h(r)+.17,.12)
                    yield 'jade' if i%3 else 'emerald',m.apply_scale([1,1,s])
                tip = .64+1.9*(abs(x+.25)/(w+2))**12
                yield 'crest',solid(np.column_stack((x+.25+(_U-.5)*(.46-.42*_V),
                                    seat+1.6+tip*_V,s*(d+2)+.14*(_W-.5)+s*.45*_V)))
            yield 'gold',block(-w-2,w+2,seat+1.45,seat+1.67,s*(d+2)-.15,s*(d+2)+.15)
            x = s*(w+1.9)
            yield "barge",block(x-.15,x+.15,seat+1.22,seat+1.6,-d-2,d+2)
            for j in range(21):
                z = (j-10)*(d+2)/11
                x = s*(w+1.9)
                yield 'fret',block(x-.1,x+.1,seat+1.6,h(abs(z))+.15,z-.1,z+.1)
    yield 'gold',block(-14,14,22.39,22.75,-.22,.22)


def approach():
    yield from place(gateway(),0,-32)
    for x in range(-20,21,4):
        for z in (-40,-24):
            yield 'stilt',block(x-.68,x+.68,0,2.2,z-.68,z+.68)
        yield 'stringer',block(x-.38,x+.38,2.2,2.75,-44,-16)
        if abs(x)>4:
            yield 'stilt',block(x-.68,x+.68,0,2.2,-17.7,-16.34)
    for i in range(112):
        z = -44+i*.25
        yield 'deck',block(-22,22,2.75,3,z,z+.248)
    for s in (-1,1):
        for i in range(56):
            z = -44+i*.5
            yield 'baluster',block(s*21.5-.09,s*21.5+.09,3,4.3,z,z+.18)
        yield 'gold',block(s*21.5-.14,s*21.5+.14,4.3,4.5,-44,-16)
