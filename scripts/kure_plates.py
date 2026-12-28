"""python -m scripts.kure_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kure import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cheek='ce6933',spindle='71301f',bush='aa813c',sheave='425e69',
                  cotter='ffbf39',way='ecaa54',web='cd502c',carrier='af3921',
                  rope='ffe8a8',rib='d19b62',load='c28546',runway='b65d36',pad='726763')
    path = OUT/'kure.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.45,-1],[0,12,0],94,None),
             ('interior',[.46,.46,-1],[12,9,-22],32,None),
             ('section',[0,0,-1],[0,14,0],57,None),
             ('joinery',[.72,.36,-1],[8,13,-24],5.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>-33)&(x>0)&(x<23)&(y<18)
        if i==2:
            return ((abs(z)<2.6)&~np.isin(roles,['plaster','barge']))|np.isin(roles,['plate','runway','ridge','ishi'])
        if i==3:
            keep = (abs(x-8)<2)&(abs(z+24)<2)&np.isin(roles,['spindle','cotter','cheek','bush','sheave'])
            tri[keep&(roles=='cotter'),:,1] -= 1.1
            tri[keep&(roles=='cheek'),:,2] += 1.65*np.sign(z[keep&(roles=='cheek')]+24)[:,None]
            tri[keep&(roles=='spindle'),:,2] -= .95
            return keep
        return np.ones(len(tri),bool)
    compare('kure',tri,rgb,views,filters)


if __name__=='__main__':
    main()
