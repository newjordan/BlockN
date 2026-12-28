"""python -m scripts.heddal_plates [--reload]"""
import sys
import numpy as np
from core.architecture import stave
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tar='453638',pine='654433',pitch='513831',crest='bf7237',comb='ca8041',
                  dragon='bc672c',jaw='cf853f',horn='efaf51',eye='ffdc57',tooth='ae5c2c',
                  gablewood='884d2e',mast='ae6a37',scissor='e6a050',torus='ebad59',pin='ffe589',
                  jamb='884322',vine='ffbf56',boss='ffcf69',knee='db894b',pad='938881',saltire='d28b4b')
    path = OUT/'heddal.glb'
    if '--reload' not in sys.argv:
        export(path,stave.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.74,.39,-1],[0,11,0],52,None),
             ('interior',[.28,-.24,-1],[0,12,4],23,(2,-6)),
             ('section',[0,0,-1],[0,12,0],29,(2,1.6)),
             ('joinery',[-.38,.22,-1],[0,16.9,2],13,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            return (abs(z-2)<.5)&np.isin(roles,['scissor','mast','plate','principal','pin','collar','torus','knee'])
        if i==1:
            return abs(x)<8.9
        return np.ones(len(tri),bool)
    compare('heddal',tri,rgb,views,filters)


if __name__=='__main__':
    main()
