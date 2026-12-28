"""python -m scripts.aizu_plates [--reload]"""
import sys
import numpy as np
from core.architecture import aizu
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast='82351c',fork='a34422',joist='c17735',land='cc823d',nose='ae6025',
                  tusk='ffcf56',pale='c34929',rail='832810',pad='aba599',stave='d69d61',
                  hoop='482c25',floor='a05731',partition='9b5421',cap='ffbf42',landing='e7b469')
    path = OUT/'aizu.glb'
    if '--reload' not in sys.argv:
        export(path,aizu.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.8,.32,-1],[0,21,0],49,None),
             ('interior',[.5,1,-1],[0,11,0],29,None),
             ('section',[0,0,-1],[0,21,0],48,(2,0)),
             ('joinery',[1,.6,-1],[10,8.6,0],2.2,None)]

    def filters(i):
        if i==1:
            return (tri[:,:,1].max(1)<16) & ~np.isin(roles,['stave','hoop'])
        if i==3:
            keep = np.isin(roles,['mast','fork','joist','land','nose','tusk']) & (tri[:,:,0].max(1)>9) & (abs(tri[:,:,2].mean(1))<1)
            tri[roles=='tusk',:,2] -= .63
            return keep
        return np.ones(len(tri),bool)
    compare('aizu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
