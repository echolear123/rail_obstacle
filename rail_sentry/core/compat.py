"""环境兼容：禁止 ultralytics 自动 pip 安装；cv 环境缺 lap 时用 scipy 提供 lap.lapjv 兼容实现。"""

import os
import sys


def ensure_lap():
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    try:
        import lap  # noqa: F401

        return
    except Exception:
        pass

    import types

    import numpy as np
    from scipy.optimize import linear_sum_assignment

    def lapjv(cost_matrix, extend_cost=False, cost_limit=np.inf, return_cost=True):
        cost = np.asarray(cost_matrix, dtype=np.float64)
        n, m = cost.shape
        x = np.full(n, -1, dtype=np.int64)
        y = np.full(m, -1, dtype=np.int64)
        total = 0.0
        row, col = linear_sum_assignment(cost)
        for r, c in zip(row, col):
            if cost[r, c] <= cost_limit:
                x[r] = c
                y[c] = r
                total += cost[r, c]
        return (total, x, y) if return_cost else (x, y)

    mod = types.ModuleType("lap")
    mod.__version__ = "0.5.12"
    mod.lapjv = lapjv
    sys.modules["lap"] = mod
