"""python -m scripts.screen_plates [--reload]"""
from dataclasses import replace
import sys
from PIL import Image, ImageDraw
from core.architecture import build, export_mesh_artifact
from .precinct_plates import OUT, REQUEST, inspect, geometry, view


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plate = Image.new('RGB',(1200,1260),'#25232b')
    for col,setting in enumerate(('open','closed')):
        path = OUT/f'screens-{setting}.glb'
        if '--reload' not in sys.argv:
            result = build(replace(REQUEST, parameters={'precinct':True,'screens':setting}))
            assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status=='fail']
            export_mesh_artifact(result.scene,path)
        parts = inspect(path,setting)
        tri,rgb,boxes = geometry(path)
        hits = [p for p in parts if abs(p.position[0]+15.5)<.75+p.dimensions[0]/2
                and abs(p.position[2]+3)<.2+p.dimensions[2]/2
                and abs(p.position[1]-1.75)<1.05+p.dimensions[1]/2]
        assert bool(hits) == (setting=='closed')
        print(setting,len(boxes),'members',len(tri),'faces',len(hits),'passage hits')
        for row,(label,eye,target,width,cut) in enumerate([
            ('exterior',[.48,.23,-1],[-15.5,3.1,-1],15,None),
            ('interior',[.28,.16,1],[-15.5,2,-3],7.6,None),
            ('section',[-1,.12,-.31],[-15.5,2.1,-3],5.5,(0,-15.7))]):
            mask = (abs(tri[:,:,0].mean(1)+15.5)<6) & (tri[:,:,2].mean(1)>-6.1)
            if row==2:
                mask &= tri[:,:,0].min(1)<-15.4
            if row==1:
                mask &= tri[:,:,2].max(1)<-.2
            im = view(tri[mask],rgb[mask],eye,target,width,(1200,780),cut)
            x,y = col*600,row*420
            plate.paste(im.resize((600,390),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(plate).text((x+12,y+393),setting+' / '+label,font_size=17)
    plate.save(OUT/'screens.png')


if __name__ == '__main__':
    main()
