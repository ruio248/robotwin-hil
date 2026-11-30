from common import *

task = TASKS[0]
folder = OUT/task
folder.mkdir(parents=True, exist_ok=True)
path = folder/'screened.json'
if not path.exists():
    ev, cfg, args = setup(task)
    ev.freeze_manifest(ev.class_decorator(task), args,
                       dict(cfg, seed=2, freeze_manifest=str(path)),
                       'seen', 430000, 12)
rows = read(path)['episodes']
assert len(rows) == len({r['scene_seed'] for r in rows}) == 12
old = read(REPO/'outputs/failure_shoes_20261129'/task/'split.json')
new = read(REPO/'outputs/offline_q_oracle_benchmark_20261130/collect50'/task/'screened.json')
excluded = set(old['train']+old['validation']+old['evaluation'])
excluded.update(r['scene_seed'] for r in new['episodes'])
assert not set(r['scene_seed'] for r in rows) & excluded
plan = []
for index, row in enumerate(rows):
    phase_index = index % 4
    plan.append(dict(scene_seed=row['scene_seed'], official_episode_index=index,
                     query_index=(0, 4, 8, 12)[phase_index],
                     planned_phase=('initial', 'early', 'middle', 'late')[phase_index],
                     split='development' if index < 8 else 'final'))
write(OUT/'anchor_plan.json', dict(anchors=plan,
      selection_rule='first 12 accepted scenes from expert screening at seed 430000; query indices 0,4,8,12 repeated; fixed before SFT rollout outcomes'))
write(folder/'scenes.json', dict(evaluation=[]))
(folder/'scenes.sha256').write_text(digest(folder/'scenes.json'))
