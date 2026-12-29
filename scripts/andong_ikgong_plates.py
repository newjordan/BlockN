"""python -m scripts.andong_ikgong_plates [--reload]"""
import sys
import numpy as np
from core.architecture.andong_ikgong import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine='a34127',fork='cc6326',wing='188778',drift='ffc327',jade='257766',
                  gold='eaa259',earth='79664e',sand='c6ad82',path='cfcab8',step='b6ab99',
                  paper='ffeac7',rafter='bc794a')
    name = 'andong_ikgong'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.43,.69,-1],[0,8,44],121,None),
             ('interior',[.52,.38,-1],[0,12,49],22,None),
             ('section',[1,0,0],[0,12,49],19,None),
             ('joinery',[1,.65,-.75],[0,15.6,44.6],3.9,None)]

    def filters(i):
        if i==3:
            mask = np.isin(r,['fork','wing','drift'])&(abs(x)<1)&(abs(z-45)<2.1)
            tri[r=='wing',:,1] += 1.05
            for s in (-1,1):
                tri[(r=='drift')&((z-45)*s>0),:,0] += s*1.12
            return mask
        if i==2:
            return (tri[:,:,0].min(1)<.65)&(tri[:,:,0].max(1)>-.65)&(abs(z-49)<9)
        if i==1:
            return (abs(x)<14)&(abs(z-49)<7)&(y<16.5)&(r!='earth')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
