"""python -m scripts.reuss_stern_plates [--reload]"""
import sys
import numpy as np
from core.architecture.reuss_stern import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(summer='ba5029',spandrel='ed9f54',forelock='129f94',node='a44727',
                  copper='35867e',gold='ffd34b',river='467989',glass='389ab0',
                  chord='c76230',web='ffbe60',pillar='aa4424',knee='ffb85d',spindle='e4a759')
    name = 'reuss_stern'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.41,.55,-1],[0,22,0],132,None),
             ('interior',[1,.42,-.62],[18,25,0],27,None),
             ('section',[0,0,-1],[32,17,0],62,None),
             ('joinery',[.63,.48,-1],[33,21.6,-3.65],6.3,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['summer','spandrel','forelock'])&(abs(x-33)<1)&(z<1)
            tri[r=='forelock',:,0] += 1.55
            tri[r=='summer',:,1] += 1.9
            return keep
        if i==1:
            return ((x<26)|(r=="plate"))&(x>0)&(z>-5)&(abs(z)<10)&(y>17)&(y<33)&~np.isin(r,['kawara','copper'])
        if i==2:
            return (x>8.55)&(y<32)&(z>-.01)&~np.isin(r,["river","gold","nuki","stave"])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
