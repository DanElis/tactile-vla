"""Сервер опубликованных весов ForceVLA (HF hanxuan2003/ForceBench-ForceVLA) для ForceBench.

Штатный baselines/forcevla/serve.py принимает только веса с файлом forcebench_identity.json,
которого у выложенных весов нет. Здесь та же модель и те же преобразования (make_config +
create_trained_policy из ForceBench), но без этой проверки: подлинность весов проверяется по
SHA256SUMS при скачивании. Файл identity мы не подделываем, в метаданных честно пишем "unverified".
"""
import argparse
import functools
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
    example = {"state": np.zeros(7, np.float32), "eef_wrench": np.zeros(6, np.float32),
               "image": np.zeros((224, 224, 3), np.uint8), "wrist_image": np.zeros((224, 224, 3), np.uint8),
               "prompt": "warm up"}
    for label in ("первый вызов (компиляция)", "второй вызов"):
        started = time.time()
        actions = np.asarray(policy.infer(dict(example))["actions"])
        log(f"{label}: {time.time() - started:.2f} с, actions {actions.shape}")
    if actions.shape != (50, 7) or not np.isfinite(actions).all():
        raise SystemExit(f"неверный ответ модели: {actions.shape}")
    # Запросы от всех копий сцены идут по очереди; без этого долгая очередь рвёт соединения по ping-таймауту
    wps._server.serve = functools.partial(wps._server.serve, ping_interval=None)
    log(f"готов: 127.0.0.1:{args.port}")
    wps.WebsocketPolicyServer(policy=policy, host="127.0.0.1", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
