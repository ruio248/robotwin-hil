from common import *

task = TASKS[0]
folder = OUT/task
folder.mkdir(parents=True, exist_ok=True)
path = folder/'screened.json'
if not path.exists():
    ev, cfg, args = setup(task)
    ev.freeze_manifest(ev.class_decorator(task), args,
                       dict(cfg, seed=2, freeze_manifest=str(path)),
                       'seen', 420000, 50)
rows = read(path)['episodes']
assert len(rows) == 50 and len({r['scene_seed'] for r in rows}) == 50
old = read(REPO/'outputs/failure_shoes_20261129'/task/'split.json')
assert not set(r['scene_seed'] for r in rows) & set(old['train']+old['validation']+old['evaluation'])
write(folder/'scenes.json', dict(evaluation=[]))
(folder/'scenes.sha256').write_text(digest(folder/'scenes.json'))
