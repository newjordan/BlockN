"""python -m scripts.kuwana_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kuwana import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc04a',red='ce321d',hashira='622c1c',paper='ffeddf',crib='383235',
                  shoe='227276',journal='ffc541',heel='aa4822',hijiki='da5923',boss='efad42',
                  revetment='473236',plank='c48954',mitre='a33119',brace='db5019')
    path = OUT/'kuwana.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.69,-1],[0,17,0],139,None),
             ('interior',[.68,.46,-1],[0,10,0],30,None),
             ('section',[0,0,-1],[-20,12,-26],49,(2,-27)),
             ('joinery',[.56,.68,-1],[-30.35,-.4,-26],4.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<9)&(abs(z)<11)&~np.isin(roles,['renji','paper'])&(tri[:,:,1].max(1)<13.8)&(y>6.8)
        if i==2:
            return (z<-17)&(abs(x+20)<31)
        if i==3:
            keep = (abs(x+30.35)<1)&(abs(z+26)<1)&(y<5)&np.isin(roles,['heel','shoe','journal','bed'])
            tri[roles=='bed',:,1] -= 1.15
            tri[roles=='shoe',:,1] -= .85
            tri[roles=='heel',:,1] += .62
            return keep
        return np.ones(len(tri),bool)
    compare('kuwana',tri,rgb,views,filters)


if __name__=='__main__':
    main()
