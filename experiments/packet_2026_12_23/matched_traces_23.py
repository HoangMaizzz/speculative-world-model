"""Paired fixed-horizon comparisons on archived traces, conditional on identical external trajectories."""
import json
import zipfile

import numpy as np

from experiments_common import ROOT


def same(left, right):
    keys = ('draft', 'accepted', 'offset', 'emitted', 'branches', 'main_accepted')
    return (left['tokens'] == right['tokens']
            and len(left['rounds']) == len(right['rounds'])
            and all(all(x[k] == y[k] for k in keys)
                    for x, y in zip(left['rounds'], right['rounds'])))


def stats(rows, names):
    first = names[0]
    selected = [row for row in rows if all(same(row[first], row[k]) for k in names[1:])]
    print('matched', len(selected), 'rounds', sum(len(row[first]['rounds']) for row in selected))
    ix = np.random.default_rng(23).integers(0, len(selected), (10000, len(selected)))
    for name in names:
        def col(key):
            return np.array([row[name]['counts'][key] for row in selected], float)

        ms = col('wall_ms')
        q = col('draft_forwards')
        print(name, int(q.sum()), round(ms.sum() / sum(len(row[first]['tokens']) for row in selected), 4))
        if name == first:
            ref = ms
        else:
            ratios = ref[ix].sum(1) / ms[ix].sum(1)
            print('speed vs first', np.round([ref.sum()/ms.sum(), *np.percentile(ratios, [2.5, 97.5])], 5))


if __name__ == '__main__':
    for suite in ['placement', 'decoy', 'staged', 'llamagrid']:
        print(suite)
        with zipfile.ZipFile(ROOT / f'full_eval_results_{suite}.zip') as z:
            data = [json.loads(z.read(f'rows/{i:03d}.json'))['runs'] for i in range(200)]
            assert len(set(json.loads(z.read(f'rows/{i:03d}.json'))['prompt'] for i in range(200))) == 200
        methods = {'placement': ['fuse_only'], 'decoy': ['fuse_fake+mem_all', 'fuse_fake0+mem_all']}
        names = methods.get(suite, ['chain_store+mem_frozen', 'fuse_store+mem_frozen', 'chain+mem_all'])
        stats(data, names + ['fuse_only+mem_all'])
