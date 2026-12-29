"""python -m scripts.mara_dinti_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mara_dinti import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tooth="e57a32",socket="fcb951",pin="00bcba",post="a34f29",brace="d68949",gold="ffc453",bronze="d58838",lip="ffce54",log="965432",glass="57abaf",red="b3291f",copper="70ab98",seat="ce8240",gable="aa6435")
    name = 'mara_dinti'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.42,-.62],[0,28,3],94,None),
             ('interior',[.42,.48,-1],[0,6,19],29,None),
             ('section',[-1,0,0],[0,33,4],82,(0,0)),
             ('joinery',[.75,.78,-1],[5.6,8.7,-23.6],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = (y<=8)&(tri[:,:,2].min(1)<-22)&(tri[:,:,0].max(1)>4)&np.isin(r,['tooth','socket','pin'])
            tri[r=="socket",:,1] += 1.32
            tri[r=="tooth",:,0] += .85
            tri[r=='pin',:,1] += 2.59
            return keep
        if i==1:
            return (z>6)&(y<15)&(x<8.6)&~np.isin(r,['kawara','copper'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
