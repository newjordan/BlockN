"""python -m scripts.klokke_plates [--reload]"""
import sys
import numpy as np
from core.architecture import klokke
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bronze="db9942",bolt="38a299",head="38a299",tusk="ff4422",standard="c58946",tar='453638',pine='654433',pitch='513831',crest='bf7237',comb='ca8041',
                  dragon='bc672c',jaw='cf853f',horn='efaf51',eye='ffdc57',tooth='ae5c2c',
                  gablewood='884d2e',mast='ae6a37',scissor='e6a050',torus='ebad59',pin='ffe589',
                  jamb='884322',vine='ffbf56',boss='ffcf69',knee='db894b',pad='938881',saltire='d28b4b')
    path = OUT/'klokke.glb'
    if '--reload' not in sys.argv:
        export(path,klokke.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.37,-1],[6,13,0],66,None),
             ('interior',[.28,-.24,-1],[0,12,4],23,(2,-6)),
             ('section',[0,0,-1],[0,12,0],29,(2,1.6)),
             ('joinery',[.88,.55,1],[0,17.18,2],1.35,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            tri[roles=="scissor",:,2] -= .11
            tri[np.isin(roles,["tusk"]),:,0] -= .28
            return (abs(z-2)<.6)&np.isin(roles,["scissor","bolt","head","tusk"])
        if i==1:
            return (abs(x)<8.9)&(z<17)
        if i==2:
            return abs(x)<14
        return np.ones(len(tri),bool)
    compare('klokke',tri,rgb,views,filters)


if __name__=='__main__':
    main()
