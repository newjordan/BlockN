"""python -m scripts.nagoya_ogi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya_ogi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(arbor='249787',button='ffb323',lacquer='c23620',hinoki='ffdc98',
                  gold='e69b24',mat='b8bd79',post='ad4224',masu='eb963a')
    path = OUT/'nagoya_ogi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.19,.92,1],[0,5,0],130,None),
             ('interior',[.31,.48,1],[0,3,42],20,None),
             ('section',[0,0,1],[0,7,54],21,None),
             ('joinery',[.9,.35,1],[0,2.62,54.6],2.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<9)&(tri[:,:,1].max(1)<8.01)&(z>27)&(z<49)
        if i==2:
            return ((abs(x)<10)&(z>49)&(z<55.5)) | (np.isin(roles,["ridge","sill"])&(z>19)&(tri[:,:,2].min(1)>19)&(abs(tri[:,:,0]).max(1)<9))
        if i==3:
            keep = (z>53)&(z<56)&(abs(x)<6)&np.isin(roles,['arbor','button','lacquer','hinoki','gold'])&(y<9)
            tri[keep&(roles=='button'),:,2] += .36
            return keep & ((roles=='arbor')|(roles=='button')|(z<54.23)|(z>55.1))
        return np.ones(len(tri),bool)
    compare("nagoya_ogi",tri,rgb,views,filters)


if __name__=='__main__':
    main()
