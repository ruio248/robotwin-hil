"""Compare the online image-to-Q path with the historical Oracle score archive."""
import numpy as np
import torch
from common import BENCH, HISTORY, REPORT, assets, read, write
from evaluate import Q, encode_views, load_encoder, score

def main():
    torch.set_num_threads(3)
    q, _, spec = assets()
    ck = torch.load(q, map_location='cpu', weights_only=False)
    model = Q(ck['normalization']).cuda().eval()
    model.load_state_dict(ck['model'])
    encoder = load_encoder(spec['encoder'], 'imagenet', 'cuda')
    rows = []
    for anchor in read(HISTORY / 'MC_Q_ORACLE_BASELINE_PARITY.json')['anchors']:
        seed = anchor['scene_seed']
        index = int(anchor['query_index'])
        path = BENCH / 'oracle12/place_dual_shoes/data' / f'{seed}_sft.npz'
        with np.load(BENCH / 'oracle12' / str(seed) / 'pool.npz') as pool, np.load(path) as trace:
            rgb = trace['rgb']
            assert np.array_equal(rgb[index], pool['anchor_rgb'])
            online = encode_views(encoder, [[im] for im in rgb[index]], 'cuda')[0]
            replay = encode_views(encoder, [list(rgb[:, c]) for c in range(3)], 'cuda')[index]
            assert np.allclose(trace['query_features'][index], replay, atol=1e-5, rtol=0)
            def predict(features):
                return score(model, features, pool['anchor_state'], pool['chunks'],
                             int(pool['task_step']), int(pool['step_limit']))
            archived_path, live_path = predict(replay), predict(online)
        old = np.asarray(anchor['scores'])
        archived_error = float(np.max(np.abs(archived_path - old)))
        assert archived_error < 1e-4
        rows.append(dict(scene_seed=seed, archive_batch_max_abs_error=archived_error,
                         live_single_frame_max_abs_error=float(np.max(np.abs(live_path - old))),
                         live_max_agrees=bool(old.argmax() == live_path.argmax()),
                         live_min_agrees=bool(old.argmin() == live_path.argmin())))
    assert len(rows) == 12
    write(REPORT / 'score_parity.json', dict(candidates=384, anchors=rows, archive_max_abs_error=max(r['archive_batch_max_abs_error'] for r in rows),
          live_max_abs_error=max(r['live_single_frame_max_abs_error'] for r in rows)))
    print('Verified 384 archived scores and recorded the historical single-frame live encoder comparison.', flush=True)

if __name__ == '__main__':
    main()
