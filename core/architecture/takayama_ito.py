"""Takayama Ito — conjectural night karakuri court. Y up, metres."""
from .kigumi import block, sori, wedged_bent, tokyo
from .woolhall import cut_stock
from .mino import sleeve
from .inuyama_dolls import doll
from .bonsho import rod

SITES = [(16*i, 2*i*i) for i in range(-4,5)]


def crank():
    """Two independent stub tenons leave the ascending follower a clear path."""
    yield 'throw',block(-.86,.86,.9,1.1,-.1,.1)
    yield 'roller',sleeve(.76,.1,.18,True).apply_translation([0,1,0])
    for s in (-1,1):
        web = cut_stock([-.2,.2],[-.38,-.2,.2,.9,1.1,1.29],[-.32,-.2,-.1,.1,.2,.32],
                        lambda i,j,k:not(j==1 and 1<=k<=3 or j==3 and k==2))
        yield 'web',web.apply_translation([.66*s,0,0])
        shaft = cut_stock([.41,.46,.86,1.04,2],[-.2,-.08,.08,.2],[-.2,.2],
                          lambda i,j,k:not(i==2 and j==1))
        cotter = cut_stock([.86,1.04],[-.08,.08],[-.63,-.2,.2,.63],lambda *p:True)
        for role,m in [('stub',shaft),('cotter',cotter)]:
            x,y,z = m.vertices.T
            x[abs(x-1.04)<1e-8] += .08*z[abs(x-1.04)<1e-8]
            if s<0:
                m.apply_scale([-1,1,1])
            yield role,m
        yield 'journal',sleeve(.72,.2,.34,True).apply_translation([s*1.64,0,0])


def follower():
    yield 'slide',cut_stock([-.29,.29],[.64,.818,1.182,1.36],[-1.4,-1.21,1.21,1.4],
                            lambda i,j,k:j!=1 or k!=1)
    for r,m in doll(1.19):
        if r!='shoe':
            yield r,m


def motion():
    for x,z in SITES:
        for group in (crank,follower):
            for r,m in group():
                yield r,m.apply_translation([x,10,z])


def tower():
    for s in (-1,1):
        a = s*1.64
        yield 'bearing',sleeve(.64,.35,.55,False,True).apply_translation([a,10,0])
        yield 'standard',block(a-.32,a+.32,7,9.45,-.55,.55)
        yield 'guide',block(-4,4,11.6,11.8,s*.24-.1,s*.24+.1)
    for radius,foot,head in [(5,0,6),(4,7,19),(3,20,26)]:
        for z in range(-radius,radius+1,2):
            yield from wedged_bent(radius,z,foot,head)
            for s in (-1,1):
                x = s*radius
                yield from tokyo(x,head,z,1 if z>0 else -1)
                if z<radius:
                    for i in range(8):
                        depth = z+.25*i
                        yield 'lath',block(x-.06,x+.06,foot+.18,head-1,depth,depth+.088)
        for s in (-1,1):
            x = s*radius
            yield 'plate',block(x-.24,x+.24,head+.64,head+.82,-radius-1,radius+1)
            for i in range(-radius,radius+1):
                z = s*(radius+.57)
                yield 'drop',rod((i,head-1.29,z),(i,head-.51,z),.32)
                for h in (-1.38,-.51):
                    yield 'cap',block(i-.2,i+.2,head+h,head+h+.09,z-.2,z+.2)
            yield 'rail',block(-radius-.3,radius+.3,head-.51,head-.31,z-.12,z+.12)
        top = head==26
        run = radius+1.34 if top else 2.25
        yield from sori(radius+1.5,radius+1.5,run,3 if top else .94,head+.18,14)
        if not top:
            for i in range(-radius*4,radius*4):
                yield 'floor',block(i/4,i/4+.25,head+.82,head+1,-radius,radius)
            for s in (-1,1):
                z = s*(radius-.55)
                for i in range(-radius*3,radius*3+1):
                    yield 'baluster',block(i/3-.055,i/3+.055,head+1,head+2,z-.06,z+.06)
                yield 'rail',block(-radius-.2,radius+.2,head+2,head+2.14,z-.1,z+.1)
    yield 'spire',rod((0,25.71,0),(0,32,0),.23)
    for i in range(6):
        yield 'gold',rod((0,29.4+i*.4,0),(0,29.55+i*.4,0),.75-.09*i)


def members():
    yield 'court',block(-76,76,-.6,0,-14,43)
    for x,z in SITES:
        for r,m in tower():
            yield r,m.apply_translation([x,0,z])
    yield from motion()
