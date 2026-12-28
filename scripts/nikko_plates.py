"""python -m scripts.nikko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nikko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc34a',leaf='2f9087',court='948979',step='cbbaa4',
                  lacquer='a72c20',folio='285056',title='ffedba',wheel='ab3926',
                  pendant='c58148',socket='42837b',crosskey='ffb223',stub='8c3623',
                  journal='bc9854',hashira='b6442a',paper='fff4d3',scrollShelf='df7836')
    path = OUT/'nikko.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.41,.68,-1],[0,12,9],114,None),
             ('interior',[.44,.38,-1],[0,12,0],13,None),
             ('section',[-1,0,0],[2.7,20,0],34,(0,2.7)),
             ('joinery',[.65,.57,-1],[3.15,8.61,-.12],3.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (np.abs(tri[:,:,2]).max(1)<4)&(y<17.21)&(y>=8)&(abs(x)<8)
        if i==2:
            return (abs(z)<13)&(x<9)
        if i==3:
            tri[roles=='crosskey'] += [1.2,0,-.322]
            tri[(roles=='pendant')&(x<2.7)] += [-.34,0,.091]
            return (x>0)&(y<9.14)&np.isin(roles,['pendant','crosskey','socket','thrust','stub','journal'])
        return np.ones(len(tri),bool)
    compare('nikko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
