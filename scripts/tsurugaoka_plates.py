"""python -m scripts.tsurugaoka_plates [--reload]"""
import sys
import numpy as np
from core.architecture import tsurugaoka
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='668356',valley='365568',column='d0401e',hijiki='da5024',masu='f2ad37',
                  paper='ffe4ad',gilt='ffca41',summer='db9245',cross='a54224',rail='c14d29',
                  curb='a1998c',tread='d3c9b9',lantern='ac3421',keta='ce431b',kumiko='912915')
    path = OUT/'tsurugaoka.glb'
    if '--reload' not in sys.argv:
        export(path,tsurugaoka.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.59,.53,-1],[0,12,-10],94,None),
             ('interior',[.24,.54,-1],[0,22,22],28,None),
             ('section',[-1,0,0],[0,16,-12],105,(0,-.2)),
             ('joinery',[.6,.7,-1],[0,1.8,-52],8,None)]

    def filters(i):
        if i==1:
            return (tri[:,:,2].min(1)>8) & (tri[:,:,1].max(1)<32.8) & (tri[:,:,1].max(1)>15.9) & ~np.isin(roles,['kawara','valley','ridge','taruki'])
        if i==3:
            keep = np.isin(roles,['summer','cross','pad'])
            tri[roles=='cross',:,1] += .95
            return keep
        return np.ones(len(tri),bool)
    compare('tsurugaoka',tri,rgb,views,filters)


if __name__=='__main__':
    main()
