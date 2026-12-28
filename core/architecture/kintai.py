"""Kintai-inspired 180 m crossing. X along the river crossing, Y up.
Three clear arches between two shallow trestle approaches. Dimensions are
interpretive; the iron hoops are four independently removable flats.
"""
import numpy as np
import trimesh

from .garan import place
from .kigumi import block, wedged_bent

RIBS = (-2, -1, 0, 1, 2)


def span(rise):
    # Faceted parabola, with level shoes on the shared pier tables.
    grid = np.arange(-18, 19, 1.5)
    profile = rise*np.maximum(0, 1-(grid/16.5)**2)

    def timber(role, a, b, y, h, z, width):
        # A single continuous piece across every intermediate pitch break.
        stations = [a, *grid[(grid>a) & (grid<b)], b]
        vertices, faces = [], []
        for i, (x, level) in enumerate(zip(stations, np.interp(stations, grid, profile))):
            vertices.extend((x, level+y+dy, z+dz*width/2)
                            for dy,dz in [(0,-1),(h,-1),(h,1),(0,1)])
            if i:
                for j in range(4):
                    p, q = 4*i-4+j, 4*i-4+(j+1)%4
                    faces.extend([(p,q,q+4),(p,q+4,p+4)])
        k = len(vertices)-4
        faces.extend([(0,2,1),(0,3,2),(k,k+1,k+2),(k,k+2,k+3)])
        return role, trimesh.Trimesh(vertices, faces, process=False)

    for z in RIBS:
        # Four leaves, 9 m stock. No two adjacent leaves break together.
        for layer in range(4):
            cuts = [-18, *np.arange(-9-layer*1.5, 18, 9), 18]
            for a,b in zip(cuts,cuts[1:]):
                yield timber('leaf' if layer%2==0 else 'lamina', a,b,-1.5+.22*layer,.22,z,.36)
        for sign in (-1,1):
            for j in range(3):
                a,b = sorted((sign*18, sign*(16.5-1.5*j)))
                yield timber('corbel', a,b,-2.22+.24*j,.24,z,.44)
        for x in np.arange(-12.75,13,1.5):
            for sign in (-1,1):
                yield timber('cheek',x-.09,x+.09,-1.5,.88,z+sign*.2,.04)
            for y in (-1.54,-.62):
                yield timber('strap',x-.09,x+.09,y,.04,z,.44)

    for x in grid:
        yield timber('transom',max(-18,x-.15),min(18,x+.15),-.62,.3,0,5.2)
    for a in range(-18,18,6):
        for z in np.arange(-2.4,2.5,.8):
            yield timber('runner',a,a+6,-.32,.2,z,.16)
        for i in range(24):
            x = a+i*.25
            yield timber('deck',x,x+.25,-.12,.12,0,5.2)
    for z in (-2.36,2.36):
        posts = np.clip(grid,-17.86,17.86)
        for x in posts:
            yield timber('newel',x-.1,x+.1,0,1.28,z,.2)
            yield timber('bronze',x-.13,x+.13,1.28,.09,z,.26)
        for a,b in zip(posts,posts[1:]):
            for y in (.32,.68,1.04):
                yield timber('rail',a+.1,b-.1,y,.12,z,.15)

    if rise < 2:
        for x in (-9,0,9):
            seat = np.interp(x,grid,profile)-2
            for z in (-1.8,1.8):
                yield 'foot', block(x-.5,x+.5,-7,-6.5,z-.5,z+.5)
            yield from place(wedged_bent(1.8,0,-6.5,seat),x,0,1)
            # Split at pitch change to seat both faces exactly.
            for a,b in [(x-.24,x),(x,x+.24)]:
                shoe = block(a,b,seat,seat+.5,-2.4,2.4)
                top = shoe.vertices[:,1]>seat
                shoe.vertices[top,1] = np.interp(shoe.vertices[top,0],grid,profile)-1.5
                yield 'shoe', shoe


def members():
    for x in range(-72,73,36):
        yield from place(span(1.5 if abs(x)==72 else 4.6),x,0)
    for x in range(-90,91,36):
        for j in range(10):
            w = 2.1-.08*j
            y = -7+.44*j
            for i in range(-5,5):
                # Taper the upstream/downstream noses to shed the current.
                half = w*min(1,(6-abs(i+.5))/3)
                yield 'ishi', block(x-half,x+half,y,y+.44,i*.9,(i+1)*.9)
        yield 'table', block(x-1.5,x+1.5,-2.6,-2.22,-3,3)
