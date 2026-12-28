"""python -m scripts.kelantan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kelantan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='766354',gold='ffbe41',king='cc6230',tie='965326',heel='1bbcb4',
                  wedge='ffb82e',trim='a62d16',barge='d65d21',kawara='58403e',
                  collar='ee992d',dais='9d2617',screen='c18443',ridge='994015')
    path = OUT/'kelantan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.31,-1],[0,11,0],65,None),
             ('interior',[.35,.19,-1],[0,13,16],32,None),
             ('section',[0,0,-1],[0,13,0],40,None),
             ('joinery',[.79,-.47,-1],[0,15.8,0],5.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((tri[:,:,2].min(1)>9)&(tri[:,:,2].max(1)<24)&np.isin(roles,['tie','king','heel','wedge','principal','brace','outlook','post','collar','dais','gold'])&(abs(x)<12)&(y<27)) | (roles=='board')
        if i==2:
            return ((abs(z)<1.3)&(roles!='court')) | np.isin(roles,['board','ridge','nuki'])
        if i==3:
            keep = (abs(z)<1)&np.isin(roles,['king','tie','heel','wedge'])
            tri[keep&(roles=='heel')] += [0,0,-1.35]
            tri[keep&(roles=='wedge')] += [0,0,1.35]
            tri[keep&(roles=='king')] += [0,1.66,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kelantan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
