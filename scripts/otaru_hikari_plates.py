"""python -m scripts.otaru_hikari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otaru_hikari import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='f1faff',ice='9ceafb',blue='2970a2',azure='158eaa',amber='ffc13c',
                  face='d9762c',back='188583',bolt='f1ae68',kusabi='fed027',
                  post='bb5d2b',rib='27475d',rafter='d69a59',spire='ffad24',walk='d38749')
    path = OUT/'otaru_hikari.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.77,-1],[0,10,0],137,None),
             ('interior',[.34,.28,-1],[0,10,0],36,None),
             ('section',[0,0,-1],[0,23,0],52,None),
             ('joinery',[1.38,.54,-1],[0,8,-12.2],2.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(z>-6)&(z<13)&(y<21)&(roles!='snow')
        if i==2:
            return (abs(x)<14)&(z>-.5)&(z<14)&(y>=0)
        if i==3:
            keep = (abs(z+12)<.5)&(abs(x)<.51)&(abs(y-8)<.51)&np.isin(roles,['bolt','back','face','kusabi'])
            for role,d in [('back',.39),('face',-.72),('kusabi',-1.03)]:
                tri[keep&(roles==role)] += [0,.32 if role=='kusabi' else 0,d]
            return keep
        return np.ones(len(x),bool)
    compare('otaru_hikari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
