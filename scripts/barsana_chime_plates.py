"""python -m scripts.barsana_chime_plates [--reload]"""
import sys
import numpy as np
from core.architecture.barsana_chime import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ash='58647b',slate='465166',bark='384151',gold='ffc23b',oak='a85929',
                  horn='ba6431',lid='27847f',feather='ffb831',axle='87392a',pale='ebad61',
                  bronze='ec9b38',yoke='a63116',post='ac6136',pier='cd824a',rail='a32e19')
    path = OUT/'barsana_chime.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    pivot = np.array([21,17,-20.6])
    views = [('exterior',[.36,.36,-1],[0,34,0],97,None),
             ('interior',[.47,.35,-1],[18,15,-18],18,(2,-23)),
             ('section',[0,0,-1],[18,25,-18],57,(2,-18)),
             ('joinery',[.54,.55,-1],pivot+[0,.45,0],3.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            keep = (abs(x-18)<10)&(abs(z+18)<10)
            if i==1:
                keep &= (y>11)&(y<19)&~np.isin(roles,['ash','bark','post','brace'])
            return keep
        if i==3:
            keep = (np.linalg.norm(tri.mean(1)-pivot,axis=1)<1.65)&np.isin(roles,['horn','lid','feather','axle'])
            tri[keep&(roles=='lid')] += [0,.55,0]
            keys = keep&(roles=='feather')
            upper = np.flatnonzero(keys).reshape(-1,12)
            upper = upper[y[upper].mean(1)>17.61].ravel()
            tri[keys] += [.49,1.01,0]
            tri[upper] += [-.82,.25,0]
            tri[keep&(roles=='axle')] += [0,.14,-.54]
            return keep
        return np.ones(len(tri),bool)
    compare('barsana_chime',tri,rgb,views,filters)


if __name__=='__main__':
    main()
