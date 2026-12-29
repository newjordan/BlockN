"""Uroko — imagined Nagasaki Kunchi silk dragons on three rake stages. Y up, metres."""
from math import pi, tan
import numpy as np
from .woolhall import block, cut_stock, brace
from .kigumi import _U, _V, _W, solid
from .nagasaki_kunchi import turn
from .nagasaki_ja import globe, rod
from .gojunoto import members as pagoda
from .garan import place

BAYS = 24


def socket(w=.064):
    """Twin hozo in a hoop stretcher; one removable drift crosses both tongues."""
    xs = [-.29,-.2,-w,w,.2,.29]
    zs = [-.36,-.28,-.1,.1,.28,.36]
    yield 'pole',cut_stock(xs,[-7,0,.48,.62,.78],zs,lambda i,j,k:
                           not j or (k in (1,3) and 0<i<4 and (i,j)!=(2,2)))
    yield 'stretcher',cut_stock([-.23,-.2,.2,.23],[0,.48],[-1.8,*zs[1:-1],1.8],
                                lambda i,j,k:not (i==1 and k in (1,3)))
    yield 'drift',block(-w,w,.48,.62,-.54,.54)


def hoop(head):
    yield from socket()
    for j in range(32):
        a = j*pi/16
        r = 1.8+.12*_V
        m = solid(np.column_stack((.27*(_U-.5),r,r*tan(pi/32)*(2*_W-1))))
        yield 'bamboo',m.apply_transform(turn(a,0)).apply_translation([0,.24,0])
    yield 'fin',rod((0,2.16,0),(-.78,3.23,0),.16)
    if head:
        yield 'sea',globe(1,.3,0,1.9,1.96,2)
        for s in (-1,1):
            yield 'fire',globe(2.87,.24+s*.88,0,1.96,.52,1.46)
            yield 'gold',rod((1,1.3,s),(-1,3.9,2*s),.22)
            yield 'ivory',globe(2,1,1.5*s,.77,.78,.5)
            yield 'ink',globe(2.27,1,1.88*s,.37,.42,.24)
            yield 'gold',rod((4,1,s),(1,-.75,3.4*s),.08)
            for i in range(8):
                x = 2.5+.26*i
                yield 'ivory',rod((x,.94,s),(x,.38,s),.1)


def silk(k):
    # Faceted circumferential mitres. Open belly slit for the operating poles.
    for i in range(6):
        for j in range(32):
            if j in (15,16,17):
                continue
            r = 1.92+.06*_V+.16*np.sin((i+_U)*pi/6)
            m = solid(np.column_stack(((i+_U)/2,r,r*tan(pi/32)*(2*_W-1))))
            role = ('jade','fire','indigo')[k]
            if (i+abs(j-16))%6==0:
                role = 'gold'
            elif i==0:
                role = 'sea'
            yield role,m.apply_transform(turn(j*pi/16,0)).apply_translation([0,.24,0])


def height(k,i,t):
    return 11+11*k+3*np.sin(i*pi/6+k*2-t*pi/4)


def groups():
    for k in range(3):
        for i in range(BAYS+1):
            yield k,i,False,hoop(i==BAYS)
            if i<BAYS:
                yield k,i,True,silk(k)


def moving():
    for k,i,cloth,stock in groups():
        y = height(k,i,0)
        for role,m in stock:
            if cloth:
                m.vertices[:,1] += m.vertices[:,0]*(height(k,i+1,0)-y)/3
            yield role,m.apply_translation([3*i-36,y,12*k])


def stage(k):
    h = 6+11*k
    for s in (-1,1):
        z = s*3
        for x in range(-39,40,3):
            yield 'pad',block(x-.53,x+.53,0,.32,z-.53,z+.53)
            yield 'hashira',block(x-.25,x+.25,.32,h-.95,z-.25,z+.25)
            for j in range(k+1):
                y = h-.95-11*j
                for d in (-1,1):
                    yield 'knee',brace(x,y-1.78,z,d*1.43,1.78)
                yield 'nuki',block(x-1.5,x+1.5,y,y+.35,z-.25,z+.25)
        for j in range(12):
            u = .48+j*.26
            for x in range(-40,40,5):
                yield 'board',block(x,x+5,h-.25,h,*sorted((s*u,s*(u+.26))))
        for x in range(-40,40):
            yield 'joist',block(x,x+.19,h-.6,h-.25,*sorted((s*.48,s*3.5)))


def static():
    yield 'yard',block(-45,45,-.4,0,-7,54)
    yield from place(pagoda(),0,41)
    for k in range(3):
        yield from place(stage(k),0,12*k)


def members():
    yield from static()
    yield from moving()
