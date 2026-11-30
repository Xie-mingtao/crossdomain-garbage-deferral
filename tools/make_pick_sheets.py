import sys, json
from pathlib import Path
from PIL import Image, ImageDraw
root = Path(r'D:\wood\artifacts\autolearn\raw')
outdir = Path(r'D:\wood\.tmp\shots\picks'); outdir.mkdir(parents=True, exist_ok=True)
CELL, COLS, PAD, LAB = 300, 5, 10, 40
summary = {}
for cls in ['灯管', '陶瓷', '大骨头', '尿不湿']:
    d = root / cls
    if not d.is_dir(): continue
    imgs = [p for p in sorted(d.rglob('*')) if p.suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
    for bi in range(0, len(imgs), 20):
        batch = imgs[bi:bi+20]
        rows = (len(batch)+COLS-1)//COLS
        img = Image.new('RGB', (COLS*(CELL+PAD)+PAD, rows*(CELL+LAB+PAD)+PAD), (246,247,245))
        dr = ImageDraw.Draw(img)
        mapping = []
        for idx, p in enumerate(batch, 1):
            r, c0 = divmod(idx-1, COLS)
            x0 = PAD + c0*(CELL+PAD); y0 = PAD + r*(CELL+LAB+PAD)
            try:
                im = Image.open(p).convert('RGB'); im.thumbnail((CELL, CELL))
                img.paste(im, (x0+(CELL-im.width)//2, y0+(CELL-im.height)//2))
            except Exception:
                dr.text((x0+8, y0+8), 'load err', fill=(200,0,0))
            dr.rectangle([x0, y0+CELL, x0+CELL, y0+CELL+LAB], fill=(255,255,255))
            dr.text((x0+8, y0+CELL+12), '%s #%d' % (cls, idx), fill=(20,20,20))
            mapping.append({'idx': idx, 'path': str(p)})
        name = '%s_%02d' % (cls, bi//20+1)
        fp = outdir / (name + '.png')
        img.save(fp)
        json.dump(mapping, open(outdir / (name + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        summary[name] = {'file': str(fp), 'n': len(batch), 'total': len(imgs)}
json.dump(summary, open(outdir / 'index.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps({k: (v['n'], v['total']) for k, v in summary.items()}, ensure_ascii=False))