import hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, r'D:\wood')
from app.autolearn import labeling
from app.autolearn.store import AutoLearnStore
from app.autolearn.config import load_config
cfg = load_config()
th = cfg.get('thresholds', {})
store = AutoLearnStore(cfg['store']['db_path'], raw_dir=cfg['store']['raw_dir'])
root = Path(r'D:\wood\artifacts\autolearn\raw')
stats = {}
changed = []
for cls_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
    q = cls_dir.name
    acc = rej = up = 0
    for img in sorted(cls_dir.rglob('*')):
        if img.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
            continue
        try:
            res = labeling.auto_label(str(img), query_class=q,
                purity_fn=lambda _q, _e: {"purity": 1.0, "n_refs": 0},
                min_conf=float(th.get('conf', 0.80)),
                min_conf_b=float(th.get('conf_b', 0.60)),
                fine_min_conf=float(th.get('fine_conf', 0.50)))
        except Exception as e:
            continue
        status = 'accepted' if res.get('accepted') else 'rejected'
        sha1 = hashlib.sha1(img.read_bytes()).hexdigest()[:16]
        if status == 'accepted': acc += 1
        else: rej += 1
        try:
            out = store.add_candidate(sha1, str(img), triggers=('new_class',),
                auto_label=res.get('label'), label_source='consensus',
                source='relabel', consensus=float(res.get('consensus') or 0.0), status=status)
            if out.get('action') == 'updated':
                up += 1
        except Exception:
            pass
    stats[q] = {'accepted': acc, 'rejected': rej, 'updated': up}
print(json.dumps({'per_class': stats, 'db': store.stats().get('by_status')}, ensure_ascii=False, indent=1))