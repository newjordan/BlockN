"""Build the three-shot film and its plates. Run with the Cycles/bpy Python.

Every shot is rendered from placements, never from a zoomed still. Quality is
checked for the entire edition before the first frame or publication write.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / 'builds/german-castles'
STUDIES = [('neuschwanstein-inspired-palace', 'Neuschwanstein', 'BAVARIA', 'The palace on the ledge'),
           ('burg-eltz-inspired-castle', 'Burg Eltz', 'RHINELAND-PALATINATE', 'Many houses, one rock'),
           ('hohenzollern-inspired-castle', 'Hohenzollern', 'BADEN-WÜRTTEMBERG', 'A crown above the Swabian Alb')]
W, H, COUNT, FPS = 1280, 800, 96, 24


def font(size, serif=False):
    path = '/usr/share/fonts/noto/NotoSerifDisplay-Regular.ttf' if serif else '/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf'
    return ImageFont.truetype(path, size) if Path(path).exists() else ImageFont.load_default(size)


def caption(pic, index):
    _, title, region, sub = STUDIES[index]
    mask = Image.linear_gradient('L').resize((W, 182)).point(lambda v: int(v*.80))
    pic.paste((12, 23, 25), (0, H-182, W, H), mask)
    d = ImageDraw.Draw(pic)
    d.text((43, H-129), f'{index+1:02}   /   {region}', font=font(16), fill='#f4ca8c')
    d.text((41, H-113), title, font=font(53, True), fill='#fff9e9')
    d.text((44, H-37), sub, font=font(17), fill='#e5e4d8')
    return pic


def render(samples, cpu):
    for slug, *_ in STUDIES:
        report = json.loads((OUT/f'{slug}.quality.json').read_text())
        if report['status'] != 'pass':
            raise ValueError(f'{slug}: quality={report["status"]}; not rendering edition')
    with TemporaryDirectory(dir=OUT, prefix='.castles-') as staging:
        stage = Path(staging)
        covers = []
        movie = stage/'german-castles.mp4'
        cmd = ['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
               '-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','-','-an','-c:v','libx264','-preset','slow',
               '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i,(slug,*_) in enumerate(STUDIES):
                subprocess.run([sys.executable,str(Path(__file__).with_name('render_castle_photostudy.py')),
                                '--castle',slug,'--views','southwest','--width',str(W),'--height',str(H),
                                '--samples',str(samples),'--frames',str(COUNT),'--out',str(stage)]
                               + (['--cpu'] if cpu else []), check=True)
                for j in range(COUNT):
                    path=stage/f'{slug}-southwest'/f'{j:04d}.png'
                    with Image.open(path) as frame:
                        if frame.size != (W,H):raise ValueError(f'{path}: wrong frame size')
                        pic=caption(frame.convert('RGB'),i)
                    encoder.stdin.write(pic.tobytes())
                    if j==COUNT//2:
                        pic.save(stage/f'{slug}.jpg',quality=96); covers.append(pic)
            encoder.stdin.close()
            if encoder.wait():raise RuntimeError('ffmpeg did not finish')
        page=Image.new('RGB',(1800,505),'#162729'); d=ImageDraw.Draw(page)
        d.text((28,7),'Castles of Germany',font=font(56,True),fill='#faf1d7')
        d.text((1772,48),'BLOCKN   /   ARCHITECTURE STUDIES     •     NO. 01—03',anchor='ra',font=font(17),fill='#dfbe8c')
        for i,pic in enumerate(covers):page.paste(pic.resize((598,374),Image.Resampling.LANCZOS),(i*601,104))
        page.save(stage/'castles-of-germany.jpg',quality=96)
        page.thumbnail((960,500),Image.Resampling.LANCZOS);page.save(stage/'preview.jpg',quality=95)
        for path in [movie,*stage.glob('*.jpg')]:path.replace(OUT/path.name)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--samples',type=int,default=48);ap.add_argument('--cpu',action='store_true');args=ap.parse_args();render(args.samples,args.cpu)
