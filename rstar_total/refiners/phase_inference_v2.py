from itertools import product


def tile_origins(shape, core, overlap):
    if len(shape) != 3 or len(core) != 3 or len(overlap) != 3:
        raise ValueError("Need ZYX geometry")
    all_starts = []
    for n, k, o in zip(shape, core, overlap):
        if k < 1 or not 0 <= o < k or n < 1:
            raise ValueError("Bad tile geometry")
        if k >= n:
            all_starts.append([0])
            continue
        pos = list(range(0, n - k + 1, k - o))
        if pos[-1] != n - k:
            pos.append(n - k)
        all_starts.append(pos)
    return product(*all_starts)
