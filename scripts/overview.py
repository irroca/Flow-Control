"""Contact sheets include every case, in manifest order, for both fixed seeds."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    stem = "Arial Bold" if bold else "Arial"
    for file in [f"/System/Library/Fonts/Supplemental/{stem}.ttf",
                 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf']:
        try:
            return ImageFont.truetype(file,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def sheet(split,seed):
    data = {}
    for group in ['pilot','budget']:
        out = Path('results')/group
        src = (out/'index.html').read_text()
        payload = json.loads(src.split('<script id="data" type="application/json">')[1].split('</script>')[0])
        data[group]={row['id']:row['seeds'][str(seed)] for row in payload['samples'] if row['split']==split}
    heads = [('pilot','control','Canny'),('pilot','base30','30 + 30'),('pilot','base8','8 + 8'),
             ('pilot','base4','4 + 4'),('pilot','early4','4 + 4  early'),('budget','front6','6 + 2  first')]
    side,pad,margin=204,12,26
    left,top=140,122
    im=Image.new('RGB',(left+len(heads)*(side+pad)+margin-pad,top+len(data['pilot'])*(side+pad)+margin-pad),'#f7f8f6')
    d=ImageDraw.Draw(im)
    d.text((margin,20),'SD3.5 Medium    /    Canny control',font=font(28,True),fill='#17383b')
    d.text((margin,59),f'{split.upper()}   /   seed {seed}     •     DiT + ControlNet forward calls     •     1024 px outputs, shown as thumbnails',font=font(17),fill='#486060')
    for x,(_,arm,label) in enumerate(heads):
        d.text((left+x*(side+pad),89),label,font=font(20,True),fill='#165f60' if x>=4 else '#19383a')
    for y,name in enumerate(data['pilot']):
        ty=top+y*(side+pad)
        d.text((margin,ty+side//2-10),name,font=font(18,True),fill='#17383b')
        for x,(group,arm,_) in enumerate(heads):
            rec=data[group][name]
            path=rec['control'] if arm=='control' else rec['arms'][arm]['image']
            with Image.open(Path('results')/group/path) as orig:
                sample=orig.convert('RGB').resize((side,side),Image.Resampling.LANCZOS)
                im.paste(sample,(left+x*(side+pad),ty))
    im.save(f'results/{split}-{seed}.jpg',quality=93,subsampling=0,optimize=True)


if __name__=='__main__':
    for split in ('dev','test'):
        for seed in (317,941):
            sheet(split,seed)
