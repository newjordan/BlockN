"""python -m scripts.asante_kente_plates [--reload]"""
import sys
import numpy as np
from core.architecture.asante_kente import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='994223',heel='ec913e',tongue='ffc878',drift='28cabe',
                  laterite='c37b51',earth='8f3722',clay='f5dfa3',ivory='fff1cd',
                  reed='bf883e',hay='e6ad59',straw='d19c49',ebony='281719',
                  brass='ffbd28',jade='19715b',ochre='d63e17',step='ae5026')
    name = 'asante_kente'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.43,.65,-1],[0,6,1],100,None),
             ('interior',[.44,.35,-1],[0,5,18],27,(2,9)),
             ('section',[-1,0,0],[0,9,18],38,(0,0)),
             ('joinery',[.57,.68,-1],[0,17.7,24],5.9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            hall = (abs(x)<19)&(y<10.99)&(z>15.9)&~np.isin(r,['reed','hay','straw','rafter','batten'])
            dais = np.isin(r,['step','brass','ebony','ochre','jade','ivory'])&(abs(x)<10)&(z<16)&(z>3)
            return hall | dais
        if i==2:
            return ((abs(x)<2)&(z>0)) | ((z>0)&np.isin(r,["earth","step"])) | (r=="laterite")
        if i==3:
            keep = (abs(x)<2)&(abs(z-24)<1)&np.isin(r,['fork','heel','tongue','drift'])
            keep &= ~(((r=="heel")&(x>1))|((r=="tongue")&(x< -1)))
            tri[r=="heel",:,1] += 1.18
            tri[r=='tongue',:,1] += 1.65
            for sign in (-1,1):
                tri[(r=='drift')&(sign*x>0)] += [-sign*.32,0,-1.78]
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
