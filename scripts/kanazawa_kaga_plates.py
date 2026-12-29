"""python -m scripts.kanazawa_kaga_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_kaga import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='198b89',indigo='27476c',gold='ffc043',fork='b75823',liner='ffcd35',
                  blade='2d9799',lever='ed9f51',mallet='832927',paper='ffe7ab',fascia='db3722',
                  hashira='ba4426',tie='ce5322',strut='df9c59')
    path = OUT/'kanazawa_kaga.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'paper':[.22,.12,.04]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.21,.84,1],[0,12,26],135,None),
             ('interior',[.45,.55,1],[0,3,37],20,None),
             ('section',[0,0,1],[0,17,40],40,None),
             ('joinery',[.52,.47,-1],[0,1.55,24],4.1,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            work = np.isin(roles,["fork","liner","blade","lever","mallet","ishi","gold","paper"])&(abs(x)<4)&(y<4)&(y>0)
            wall = np.isin(roles,["renji","paper","ishi","hashira"])&(x<0)&(abs(x)<.22*z)&(tri[:,:,1].max(1)<6)&(y>0)
            return (work|wall|(roles=="board")&(abs(x)<.23*z))&(z>25)&(z<42)
        if i==2:
            return (abs(x)<.228*z)&(z<=40.7)&(z>=29)
        if i==3:
            keep = (abs(x)<1)&(abs(z-24)<1)&np.isin(roles,['fork','liner','blade'])
            tri[keep&(roles=='blade'),:,1] += .48
            mask = keep&(roles=='liner')
            tri[mask,:,2] += np.sign(x[mask,None])*.87
            tri[mask,:,1] += .2
            rgb[keep] *= 1.25
            return keep
        return np.ones(len(x),bool)
    compare('kanazawa_kaga',tri,rgb,views,filters)


if __name__=='__main__':
    main()
