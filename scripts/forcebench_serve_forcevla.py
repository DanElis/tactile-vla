"""Сервер опубликованных весов ForceVLA (HF hanxuan2003/ForceBench-ForceVLA) для ForceBench.

Штатный baselines/forcevla/serve.py принимает только веса с файлом forcebench_identity.json,
которого у выложенных весов нет. Здесь та же модель и те же преобразования (make_config +
create_trained_policy из ForceBench), но без этой проверки: подлинность весов проверяется по
SHA256SUMS при скачивании. Файл identity мы не подделываем, в метаданных честно пишем "unverified".
"""
import argparse
import functools
import json
import logging
import os
from pathlib import Path
import sys
import time
import types

RECIPES = {  # задача -> (снимок кода, рецепт); численно снимки одинаковы (README ForceBench)
    "weight_sort": ("base", "weight_aug24"),
    "rattle_sort": ("base", "rattle_aug24"),
    "faucet_turn": ("base", "faucet_aug25"),
    "faucet_force_turn": ("base", "faucetforce_aug30"),
    "stove_turn_on": ("base", "stove_aug25"),
    "stove_press_turn": ("stovepress_sep13", "stovepress_sep13"),
    "nut_thread": ("base", "nut_aug25"),
}


def log(*parts):
    print("[FB]", *parts, flush=True)


class FixedWrench:
    """Подменяет показания силы средними по обучающим данным: модель не узнаёт вес из датчика,
    но вход остаётся привычным (после нормализации это нули). Остальные входы не трогает."""

    def __init__(self, policy, wrench):
        self._policy, self._wrench = policy, wrench
        self.metadata = {**policy.metadata, "force_mode": "mean"}
        self._count, self._sum, self._min, self._max = 0, 0.0, None, None

    def infer(self, obs):
        import numpy as np
        real = np.asarray(obs["eef_wrench"], np.float32)
        self._count += 1
        self._sum = self._sum + real.astype(np.float64)
        self._min = real if self._min is None else np.minimum(self._min, real)
        self._max = real if self._max is None else np.maximum(self._max, real)
        if self._count in (1, 10) or self._count % 500 == 0:
            log(f"сила подменена в {self._count} запросах; настоящая: среднее {np.round(self._sum / self._count, 3).tolist()}"
                f" мин {np.round(self._min, 3).tolist()} макс {np.round(self._max, 3).tolist()}")
        return self._policy.infer({**obs, "eef_wrench": self._wrench.copy()})


def mean_wrench(checkpoint):
    """Средняя сила из norm_stats.json: state = 7 чисел положения + 6 чисел силы + нули."""
    import numpy as np
    path = next((checkpoint / "assets").glob("*/*/norm_stats.json"))
    stats = json.loads(path.read_text(encoding="utf-8"))["norm_stats"]["state"]
    mean, std = (np.asarray(stats[k], np.float32) for k in ("mean", "std"))
    if mean.shape[0] < 13 or not np.isfinite(mean[7:13]).all() or not (std[7:13] > 0).all():
        raise SystemExit(f"в {path} нет статистики силы: mean {mean.shape}, std[7:13]={std[7:13]}")
    log(f"FORCE=mean: сила = {np.round(mean[7:13], 3).tolist()}, разброс в обучении {np.round(std[7:13], 3).tolist()}")
    return mean[7:13]


def build(source, task, checkpoint, run_dir):
    snapshot, recipe = RECIPES[task]
    norms = sorted((checkpoint / "assets").glob("*/*/norm_stats.json"))
    if len(norms) != 1:
        raise SystemExit(f"ожидался один norm_stats.json в {checkpoint}/assets, найдено {len(norms)}")
    root = source / "baselines/forcevla"
    runtime = root / f"runtime_{snapshot}"
    sys.path[:0] = [str(root), str(runtime / "scripts"), str(runtime / "src"),
                    str(runtime / "packages/openpi-client/src"), str(runtime / "flaxformer")]
    sys.dont_write_bytecode = True
    # LeRobot нужен только обучению; импорт стоит в data_loader, при выводе не вызывается
    for name in ("lerobot", "lerobot.common", "lerobot.common.datasets", "lerobot.common.datasets.lerobot_dataset"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["lerobot.common.datasets"].lerobot_dataset = sys.modules["lerobot.common.datasets.lerobot_dataset"]
    from candidate_recipes import make_config
    args = argparse.Namespace(recipe=recipe, source_snapshot=snapshot,
                              repo_id=norms[0].parent.relative_to(checkpoint / "assets").as_posix())
    paths = {"base": Path("unused-for-inference"), "run": run_dir, "norm": norms[0],
             "identity": {"released_checkpoint": str(checkpoint), "receipt": "unverified", "task": task}}
    log(f"task={task} recipe={recipe} snapshot={snapshot} norm={args.repo_id}")
    return make_config(args, paths, checkpoint / "assets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--task", choices=sorted(RECIPES), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--force", choices=("real", "mean"), default="real", help="mean — вместо датчика средняя сила из обучения")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    config = build(args.source.resolve(strict=True), args.task, checkpoint, args.run_dir.resolve())

    import jax
    import numpy as np
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving import websocket_policy_server as wps
    log("jax", jax.__version__, jax.devices(), "mem_fraction", os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"))
    started = time.time()
    policy = create_trained_policy(config, checkpoint)
    log(f"веса загружены за {time.time() - started:.0f} с")
    fixed = mean_wrench(checkpoint) if args.force == "mean" else None
    example = {"state": np.zeros(7, np.float32), "eef_wrench": np.zeros(6, np.float32),
               "image": np.zeros((224, 224, 3), np.uint8), "wrist_image": np.zeros((224, 224, 3), np.uint8),
               "prompt": "warm up"}
    for label in ("первый вызов (компиляция)", "второй вызов"):
        started = time.time()
        actions = np.asarray(policy.infer(dict(example))["actions"])
        log(f"{label}: {time.time() - started:.2f} с, actions {actions.shape}")
    if actions.shape != (50, 7) or not np.isfinite(actions).all():
        raise SystemExit(f"неверный ответ модели: {actions.shape}")
    if fixed is not None:
        policy = FixedWrench(policy, fixed)
    # Запросы от всех копий сцены идут по очереди; без этого долгая очередь рвёт соединения по ping-таймауту
    wps._server.serve = functools.partial(wps._server.serve, ping_interval=None)
    log(f"сила: {args.force}")
    log(f"готов: 127.0.0.1:{args.port}")
    wps.WebsocketPolicyServer(policy=policy, host="127.0.0.1", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
