"""python -m scripts.antananarivo_diabe_plates [--reload]"""
import sys
import numpy as np
from core.architecture.antananarivo_diabe import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rose='702819',ridge='db8531',moon='37b9aa',sun='ffbb25',earth='a35b37',
                  reed='b07832',rush='d19648',straw='bc8640',horn='521b14',sunband='ffc443',
                  ochre='b34b24',ivory='ffebbd',red='ce2519',step='dfac72',boards='b47746',gable='903618')
    name = "antananarivo_diabe"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.44,.52,1],[0,16,-21],149,None),
             ('interior',[-1,.35,.33],[5,27,-71],54,(0,-1)),
             ('section',[0,0,1],[0,32,-71],48,(2,-70)),
             ('joinery',[.65,.54,1],[0,44,-71],12,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<3)&(abs(z+71)<3)&np.isin(r,['rose','ridge','moon','sun'])
            tri[keep&(r=='ridge'),:,1] += 3
            tri[keep&(r=='moon'),:,0] -= 3.2
            tri[keep&(r=='sun'),:,0] += 3.2
            return keep
        if i:
            return (z<-49)&(r!='earth')&((~np.isin(r,["horn","sunband","rush","reed","straw"])) if i==1 else (z<-63))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
