"""Shinchi lantern court, Nagasaki. Imagined five-dragon suspension rig; Y up."""
from math import atan2, cos, pi, sin
import numpy as np
import trimesh
from .garan import slope
from .kigumi import block
from .stave import _round_stock as rod


def eye(depth):
    m = trimesh.creation.annulus(.12,1,height=depth,sections=24)
    xy = m.vertices[:,:2]
    outside = np.linalg.norm(xy,axis=1)>.5
    xy[outside] *= (.32/np.max(abs(xy[outside]),axis=1))[:,None]
    return m


def vertebra(left,right):
    """Short horizontal coupler between independently pitched fork ends."""
    yield 'bridge',block(-.33,.33,-.32,.32,-.18,.18)
    for s,a in [(-1,left),(1,right)]:
        x = .65*s
        yield 'tongue',eye(.36).apply_translation([x,0,0])
        yield 'pin',trimesh.creation.cylinder(.12,1.1,sections=24).apply_translation([x,0,0])
        rot = trimesh.transformations.rotation_matrix(a,[0,0,1])
        for z in (-.32,.32):
            yield 'fork',eye(.28).apply_transform(rot).apply_translation([x,0,z])


def dragon(lane):
    z = lane*5
    nodes = [(4*i,8+2.7*sin(i*pi/6+lane*1.3)) for i in range(-12,13)]
    angles = [atan2(b-a,2.7) for (_,a),(_,b) in zip(nodes,nodes[1:])]
    for i,(x,y) in enumerate(nodes):
        for role,m in vertebra(angles[i-1] if i else 0,angles[i] if i<24 else 0):
            yield role,m.apply_translation([x,y,z])
        yield 'cord',rod([x,y+.32,z],[x,14,z],.045)
        if i==24:
            break
        a = angles[i]
        length = 2.7/cos(a)
        rot = trimesh.transformations.rotation_matrix(a,[0,0,1])
        def seat(m):
            return m.apply_transform(rot).apply_translation([x+.65,y,z])
        for d in (-.32,.32):
            yield 'rail',seat(block(.32,length-.32,-.32,.32,d-.14,d+.14))
        radius = min(1.55,.62+i*.16)
        for j in range(16):
            r = trimesh.transformations.rotation_matrix(pi*j/8,[1,0,0])
            w = radius*np.tan(pi/16)
            for u in (.54,length-.54):
                yield 'hoop',seat(block(u-.05,u+.05,radius-.1,radius,-w,w).apply_transform(r))
            color = 'amber' if j in (7,8,9) else ('jade' if lane%2 else 'silk')
            yield color,seat(block(.48,length-.48,radius,radius+.04,-w,w).apply_transform(r))
            if j%4==0:
                yield 'spoke',seat(rod([.54,0,.32],[.54,radius*cos(j*pi/8),radius*sin(j*pi/8)],.055))
        yield 'crest',seat(rod([1,radius,0],[.4,radius+.75,0],.17))
    yield 'silk',block(48.97,51, y-.95,y+1.45,z-1.28,z+1.28)
    for h in (-.75,.45):
        yield 'amber',block(51,52.9,y+h,y+h+.46,z-1,z+1)
    for s in (-1,1):
        for d,c,r in [(1.29,'ivory',.56),(1.7,'pupil',.28)]:
            yield c,trimesh.creation.icosphere(subdivisions=2,radius=r).apply_translation([50.36,y+.76,z+s*d])
        yield 'horn',rod([49.7,y+1.4,z+s*.83],[48,y+3,z+s*1.3],.22)
        yield 'horn',rod([49,y+2,z+s],[49.2,y+3,z+s*1.3],.13)
        for k in range(7):
            yield 'ivory',trimesh.creation.cone(.1,.3,sections=8).apply_transform(
                trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([51.2+k*.25,y+.45,z+s*.86])


def members():
    for lane in range(-2,3):
        yield from dragon(lane)
    for x in range(-48,49,4):
        yield 'nuki',block(x-.23,x+.23,14,14.6,-12.64,12.64)
        for s in (-1,1):
            yield 'brace',rod([x,11,s*13],[x,14,s*10.5],.21)
            for z in (13*s,19*s):
                yield 'ishi',block(x-.7,x+.7,-1,0,z-.7,z+.7)
                yield 'post',block(x-.34,x+.34,0,14,z-.34,z+.34)
                for h in (0,6,13.5):
                    yield 'sill',block(x-.3,x+.3,h,h+.48,min(12*s,20*s),max(12*s,20*s))
                for k in range(1,5):
                    yield 'arm',block(x-k*.35,x+k*.35,14.6+(k-1)*.3,14.6+k*.3,z-.3,z+.3)
            yield "tie",block(x-.26,x+.26,15.3,15.8,16*s-2.7,16*s+2.7)
            yield 'king',block(x-.23,x+.23,15.8,21.6,16*s-.23,16*s+.23)
    for s in (-1,1):
        for z in (13*s,19*s):
            yield 'plate',block(-50,50,14,14.6,z-.36,z+.36)
            yield 'girder',block(-51,51,15.8,17.346,z-.14,z+.14)
            for h in (1.7,7.7):
                yield 'rail',block(-48,48,h,h+.15,z-.1,z+.1)
                for i in range(384):
                    x = i/4-48
                    yield 'baluster',block(x,x+.08,h-1.08,h,z-.06,z+.06)
        for h in (.48,6.48):
            for i in range(32):
                z = 16*s-4+i/4
                yield 'board',block(-49,49,h,h+.14,z,z+.247)
        for side in (-1,1):
            def height(x,z):
                d = abs(z-16*s)
                return 21.6-1.7*d+.094*d*d+np.maximum(abs(x)-46,0)**2*.055
            for i in range(-100,101):
                x = i*.5
                for k in range(12):
                    z,t = sorted([16*s+side*.5*j for j in (k,k+1)])
                    yield slope('rafter',x-.1,x+.1,z,t,height,.24)
                    for u in (x-.25,x):
                        yield slope('kawara',u,u+.249,z,t,lambda a,b:height(a,b)+.24,.12)
        yield 'ridge',block(-46,46,21.96,22.46,16*s-.24,16*s+.24)
