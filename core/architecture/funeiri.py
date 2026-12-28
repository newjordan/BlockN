"""Funeiri: imagined Edo admiralty palace overlooking twin graving docks."""
from . import daibutsuden, kitamaebune as yard
from .garan import place
from .kigumi import block


def cradle_head(draw=0):
    """Withdraw both dogs outboard; the saddle falls one in four.

    Local section through one fully shored station. The saddle underside
    follows y = 1.48 + |x|/4 before release; guides keep it on station.
    """
    if not 0 <= draw <= .24:
        raise ValueError('saddle off dogs')
    for s in (-1, 1):
        dog = block(*sorted((s*.04,s*.84)),1.4,1.69,-.15,.15)
        v = dog.vertices
        top = v[:,1]>1.5
        v[top,1] = 1.48+abs(v[top,0])/4
        yield 'dog',dog.apply_translation([s*draw,0,0])
        # Paired halves form a continuous inverted V under the cap.
        saddle = block(*sorted((0,s*.64)),1.48,1.66,-.15,.15)
        v = saddle.vertices
        bottom = v[:,1]<1.5
        v[bottom,1] += abs(v[bottom,0])/4
        yield 'saddle',saddle.apply_translation([0,-draw/4,0])
        yield 'fence',block(-.88,.88,1.4,1.62,*sorted((s*.15,s*.2)))
    yield 'pad',block(-.68,.68,1.66-draw/4,1.72-draw/4,-.15,.15)


def basin(framing):
    for role,m in yard.slip():
        if role=='keelbed':
            yield from place(cradle_head(),0,round(m.centroid[2]))
        elif role != 'ishi':  # Continuous dock slab replaces individual slip footings.
            yield role,m
    for role,m in yard.vessel():
        if not framing or role in ('rib','shiki','stem','beam','step'):
            yield role,m
    # Stoplogs close the mouth between paired rebates, clear of both ways.
    for i in range(10):
        yield 'stoplog',block(-5,5,i*.4,(i+1)*.4,-29.7,-29.3)
    for s in (-1,1):
        for z in (-30,-29.3):
            yield 'jamb',block(*sorted((s*4.55,s*5)),0,4.6,z,z+.3)
        yield 'abutment',block(*sorted((s*5,s*7)),0,4,-30,-28.6)
        for i in range(8):
            a = 5+i*.25
            for z in range(-28,20,2):
                yield 'bench',block(*sorted((s*a,s*(a+.25))),0,(i+1)*.5,z,z+2)
            yield 'bench',block(*sorted((s*a,s*(a+.25))),0,(i+1)*.5,-28.6,-28)
    # Full-width stair at the head of the dock.
    for i in range(20):
        yield 'tread',block(-5,5,0,.2*(i+1),20+i*.3,20.3+i*.3)
    for s in (-1,1):
        yield 'abutment',block(*sorted((s*5,s*7)),0,4,20,26)


def palace():
    yield from daibutsuden.tier(24,16,12,9,5)
    yield from daibutsuden.tier(18,10,23,13,10)
    yield 'ridge',block(-10,10,33,34,-.48,.48)
    for i in range(6):
        yield 'dais',block(-9+i*.5,9-i*.5,i*.25,(i+1)*.25,i*.4,12)
    for i in range(-12,13):
        x = i*.45
        yield 'gold',block(x-.225,x+.225,1.5,8-.012*i*i,9,9.2)
        yield 'batten',block(x-.225,x-.175,1.5,8-.012*i*i,8.9,9)


def members():
    yield 'sea',block(-37,37,-2,3,-46,-30)
    yield 'floor',block(-30,30,-2,-1,-30,26)
    for x in (-12,12):
        yield from place(basin(x<0),x,0)
        yield 'floor',block(x-7,x+7,-1,0,-30,26)
    for a,b in ((-30,-19),(-5,5),(19,30)):
        yield 'quay',block(a,b,-1,4,-30,26)
    for r,m in yard.galleries():
        s = 1 if m.centroid[0]>0 else -1
        yield r,m.apply_translation([16*s,4,-3])
    yield 'quay',block(-30,30,-2,4,26,68)
    for r,m in palace():
        yield r,m.apply_translation([0,4,47])
