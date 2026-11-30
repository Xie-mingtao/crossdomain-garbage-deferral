import json
from pathlib import Path
from PIL import Image, ImageDraw
root = Path(r'D:\wood\artifacts\autolearn\raw')
outdir = Path(r'D:\wood\.tmp\shots\picks_all'); outdir.mkdir(parents=True, exist_ok=True)
CELL, COLS, PAD, LAB = 150, 10, 6, 22
summary = {}
for cls in ['灯管','陶瓷','大骨头','尿不湿']:
    d = root / cls
    if not d.is_dir(): continue
    imgs = [p for p in sorted(d.rglob('*')) if p.suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
    if not imgs: continue
    rows = (len(imgs)+COLS-1)//COLS
    img = Image.new('RGB', (COLS*(CELL+PAD)+PAD, rows*(CELL+LAB+PAD)+PAD), (250,250,248))
    dr = ImageDraw.Draw(img)
    mp = []
    for idx, p in enumerate(imgs, 1):
        r, c0 = divmod(idx-1, COLS)
        x0 = PAD + c0*(CELL+PAD); y0 = PAD + r*(CELL+LAB+PAD)
        try:
            im = Image.open(p).convert('RGB'); im.thumbnail((CELL, CELL))
            img.paste(im, (x0+(CELL-im.width)//2, y0+(CELL-im.height)//2))
        except Exception:
            pass
        dr.text((x0+2, y0+CELL+4), str(idx), fill=(20,20,20))
        mp.append({'idx': idx, 'path': str(p)})
    fp = outdir / (cls + '.png')
    img.save(fp)
    json.dump(mp, open(outdir / (cls + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    summary[cls] = {'file': str(fp), 'n': len(imgs), 'size': img.size}
print(json.dumps(summary, ensure_ascii=False))