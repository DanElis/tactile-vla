"""GuidedVTLA и TacForcing на UniVTAC: один цикл попыток на обе модели.

Запускает scripts/run_univtac_slowfast.sh: рабочая папка external/UniVTAC, через scripts/pystack_run.py
(без его поправок гелевые подушки не прикреплены к пальцам). Сами модели, клиенты и настройки сцены — код авторов:
  guided      policy/guidedvtla (сервер модели — отдельный процесс, порт --port);
  tacforcing  simulation/runner.py и simulation/client.py (сервер модели поднимается отсюда же).
Своё здесь: сломанная сцена пропускается, а не останавливает прогон; продолжение после падения симулятора;
режим --touch frozen: до конца чанка модель видит касание, снятое в его начале.

Итог каждой попытки — строка в <out>/results.jsonl. Время в тактах симуляции (1/120 с): у моделей разные лимиты
и разное число тактов на действие, сравнивать можно только в тактах.
"""
import argparse
import functools
import importlib
import inspect
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional  # noqa: F401  до старта Kit: иначе он подставит свою сборку
import yaml
from isaaclab.app import AppLauncher

UNIVTAC = Path.cwd()
COUNTED = ("success", "failed")
MAX_ERRORS_IN_ROW = 3


def log(*parts):
    print("\n[SF]", *parts, flush=True)  # симулятор пишет ход шагов через \r без перевода строки


def set_scene(cfg, out, scene, step_lim=None):
    """То же, что делают eval_policy.py и eval_controls.py из файла задачи."""
    cfg.save_dir = out
    cfg.obs_data_type = scene["observations"]
    for key in ("decimation", "save_frequency", "video_frequency", "random_texture"):
        if key in scene:
            setattr(cfg, key, scene[key])
    if step_lim:
        cfg.step_lim = step_lim
    cfg.reset_time_limit = 300.0
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    return cfg


class Calls:
    """Время ответов модели и размер поправок за одну попытку."""

    def __init__(self):
        self.ms = {"slow": [], "fast": []}
        self.fix, self.move, self.touch = [], [], []

    def row(self):
        out = {f"{k}_ms": round(statistics.median(v), 1) if v else None for k, v in self.ms.items()}
        out |= {f"{k}_calls": len(v) for k, v in self.ms.items()}
        # правка быстрой ветки, рядом для масштаба — на сколько чанк двигает сустав за одно действие
        out["fix_mrad"] = round(statistics.mean(self.fix), 3) if self.fix else None
        out["fix_max_mrad"] = round(max(self.fix), 3) if self.fix else None
        out["move_mrad"] = round(statistics.mean(self.move), 2) if self.move else None
        if self.touch:  # сила касания, какой её видит модель; сервер обрезает её на 1
            out["touch_level"] = [round(f(self.touch), 2) for f in (min, statistics.median, max)]
        return out


class Markers:
    """Точки на геле в том виде, в каком их записывал UniVTAC до мая 2026: на нём делали данные GuidedVTLA и проверяли TacForcing.

    Старый UniVTAC размечал точки, когда гель стоял под наклоном 12° к камере и не на своём месте, поэтому без касания
    его сетка повёрнута на 2° и сдвинута на 7-10 px, а init искажён перспективой. С коммита 35bc438 сетка ровная. Гель при
    этом стоит одинаково, разница только в том, какие его места помечены (проверено по first_markers.npz, JOURNAL 2026-12-27).
    Поэтому: place переносит точки на места авторов, от этого верны и картинки касания (нужно обеим моделям); adapt
    подставляет авторский init (на его шаг сетки делится сигнал касания) и убирает остаток, снятый при открытом захвате
    (нужно только GuidedVTLA). Место точек авторов берётся из файла GuidedVTLA.
    """

    def __init__(self, bias, init_ref):
        self.ref = {side: np.asarray(ref, np.float64).reshape(-1, 2) for side, ref in init_ref.items()}
        shift = {side: np.broadcast_to(bias[side], np.shape(init_ref[side])).reshape(-1, 2) for side in init_ref}
        self.rest = {side: self.ref[side] + shift[side] for side in self.ref}  # место без касания в данных авторов
        self.seed, self.open, self.same = None, {}, False
        self.gap, self.typical = None, None  # расхождение без касания: худшая точка и медиана по точкам
        self.placed = False

    @staticmethod
    def grid(points):
        """Шаг сетки 7x9, как его считают авторы: медиана расстояний между соседями."""
        g = points.reshape(7, 9, 2)
        steps = [np.linalg.norm(np.diff(g, axis=axis), axis=-1).ravel() for axis in (0, 1)]
        return float(np.median(np.concatenate(steps)))

    @staticmethod
    def sim(task, side):
        return task._tactile_manager.tactiles[f"{side}_tactile"].sensor.marker_motion_simulator.marker_motion_sim

    @staticmethod
    def place(sim, target):
        """Пометить те места геля, которые без касания видны в точках target (пиксели)."""
        gel = sim.reference_surface_vertices_camera.detach().cpu().numpy()  # в системе камеры, метры
        depth = (gel[sim.marker_surf_idx] * sim.marker_weight[..., None]).sum(1)[:, 2]
        if np.ptp(depth) > 2e-4:
            raise RuntimeError(f"гель без касания не плоский: глубина точек {1000 * depth.min():.2f}..{1000 * depth.max():.2f} мм")
        lens = np.asarray(sim.camera_intrinsic, np.float64)
        points = (target - lens[:2, 2]) / lens[[0, 1], [0, 1]] * depth.mean()
        middle = (gel[:, :2].min(0) + gel[:, :2].max(0)) / 2  # _gen_marker_weight ждёт точки от середины геля
        sim.marker_surf_idx, sim.marker_weight = sim._gen_marker_weight(points - middle)

    def watch(self, task, out):
        """Снимать точки перед первым движением каждой сцены: захват ещё открыт, геля ничего не касается."""
        move = task.move

        def watched(*args, **kwargs):
            if task.in_pre_move and self.seed != task.cfg.seed:
                self.capture(task, out)
            return move(*args, **kwargs)

        task.move = watched

    def capture(self, task, out):
        """Снять точки при открытом захвате: зовётся перед первым движением каждой сцены."""
        fingers = [float(q) for q in task._robot_manager.get_observations(["joint"])["joint"][7:9]]
        if min(fingers) < 0.01:
            raise RuntimeError(f"захват закрыт ({fingers}), место точек без касания не снять")
        first, gaps, far, same = not self.open, [], [], []
        for side, ref in self.ref.items():
            sim = self.sim(task, side)
            read = lambda: np.asarray(torch.as_tensor(sim.gen_marker_flow()).detach().cpu().numpy(), np.float64)[:, :len(ref)]  # noqa: B023,E731
            init, cur = read()
            if not self.placed and np.abs(init - ref).max() > 1.0:
                log(f"точки {side}: до переноса init расходится с эталоном авторов на {np.abs(init - ref).max():.1f} px, "
                    f"сами точки на {np.abs(cur - self.rest[side]).max():.1f} px")
                self.place(sim, self.rest[side])
                init, cur = read()
            self.open[side] = init, cur
            off = cur - self.rest[side]
            gaps.append(float(np.abs(off).max()))
            far += np.linalg.norm(off, axis=1).tolist()
            same.append(float(np.abs(init - ref).max()) <= 1.0)
            if first:
                log(f"точки {side} без касания, захват открыт на {1000 * sum(fingers):.0f} мм: init расходится с эталоном авторов "
                    f"на {np.abs(init - ref).max():.1f} px, сами точки на {gaps[-1]:.1f} px (средний сдвиг "
                    f"{off[:, 0].mean():+.1f}, {off[:, 1].mean():+.1f}, без него худшая точка на {np.abs(off - off.mean(0)).max():.1f}); шаг сетки: init авторов {self.grid(ref):.1f}, "
                    f"точки авторов {self.grid(self.rest[side]):.1f}, наши init {self.grid(init):.1f}, точки {self.grid(cur):.1f}")
        self.placed = True  # перенос держится до конца процесса: сброс сцены разметку не трогает
        self.gap, self.typical, self.same = max(gaps), statistics.median(far), all(same)
        if first:
            log("разметка геля как у авторов, перенос не нужен" if self.same else "точки перенесены на места авторов")
            arrays = {f"{side}_{name}": value for side in self.ref for name, value in (
                ("ref", self.ref[side]), ("rest", self.rest[side]), ("init", self.open[side][0]), ("cur", self.open[side][1]))}
            np.savez(out / "first_markers.npz", **arrays)
        if self.gap > 3:
            raise RuntimeError(f"точки геля без касания в {self.gap:.1f} px от места в данных авторов, перенос не сработал")
        self.seed = task.cfg.seed

    def convert(self, side, marker):
        """(2, 64, 2) наших координат -> то же в координатах авторов. Точку, ушедшую за край кадра, симулятор выбрасывает
        и сдвигает остальные, поэтому номер точки ищется по init: он у каждой точки свой и не меняется."""
        marker = np.asarray(marker, np.float64)
        init, cur = self.open[side]
        index = np.abs(marker[0][:, None] - init[None]).max(-1).argmin(1)
        return np.stack([self.ref[side][index], marker[1] - cur[index] + self.rest[side][index]]).astype(np.float32)

    def adapt(self, observation, seed):
        if self.seed != seed:
            raise RuntimeError("место точек без касания для этой сцены не снято")
        if self.same:
            return observation
        tactile = dict(observation["tactile"])
        for side in self.ref:
            raw = torch.as_tensor(tactile[f"{side}_tactile"]["marker"]).detach().cpu().numpy()
            tactile[f"{side}_tactile"] = {**tactile[f"{side}_tactile"], "marker": self.convert(side, raw)}
        return {**observation, "tactile": tactile}


class Guided:
    """Медленная ветка строит чанк, быстрая правит его каждые 4 действия."""

    def __init__(self, args):
        self.args, self.calls, self.policy, self.markers = args, Calls(), None, None
        root = UNIVTAC / "policy" / "guidedvtla"
        self.scene = yaml.safe_load((root / f"task_config_{args.sf_task}.yml").read_text())
        self.deploy = yaml.safe_load((root / f"{args.sf_task}.yml").read_text())
        self.deploy.update(task_name=args.sf_task, task_config=f"task_config_{args.sf_task}", host="127.0.0.1", port=args.port)

    def make_task(self):
        module = importlib.import_module(f"envs.{self.args.sf_task}")
        cfg = set_scene(module.TaskCfg(), self.args.out, self.scene, self.scene["step_lim"])
        return module.Task(cfg, mode="eval")

    def connect(self):
        client = importlib.import_module("policy.guidedvtla.policy_client")
        # с websockets 15 клиент сам рвёт связь, если сервер молчит 40 с, а первая компиляция модели дольше
        if "ping_interval" in inspect.signature(client.connect).parameters:
            client.connect = functools.partial(client.connect, ping_interval=None)
        base = importlib.import_module("policy.guidedvtla.deploy").Policy
        frozen, touch_keys = self.args.touch == "frozen", ("tactile", "tac_win_l", "tac_win_r")
        runner = self

        class Policy(base):
            def _push(self, observation):
                super()._push(runner.markers.adapt(observation, runner.seed) if runner.markers else observation)

            def encode_obs(self, observation):
                request = super().encode_obs(observation)
                if self.step % self.execute_steps == 0:
                    self.touch_at_start = {k: request[k] for k in touch_keys}
                elif frozen:
                    request.update(self.touch_at_start)
                return request

        self.policy = Policy(self.deploy)
        if self.policy._feat.bias is not None:
            self.markers = Markers(self.policy._feat.bias, self.policy._feat.init_ref)
        else:  # такие задачи считают сдвиг от первого кадра
            log("ВНИМАНИЕ: для этой задачи у авторов нет эталона точек, картинки касания останутся с нашей разметкой геля")
        ask, self.last = self.policy.client.infer, None

        def infer(request):
            slow, t0 = "images" in request, time.perf_counter()
            reply = ask(request)
            self.calls.ms["slow" if slow else "fast"].append((time.perf_counter() - t0) * 1000)
            actions = np.asarray(reply["actions"])
            step, stride = request["schedule"][3], request["schedule"][4]
            self.calls.touch.append(float(request["tactile"][1]))
            if slow:
                self.calls.move.append(float(np.abs(actions[1:stride, :7] - actions[:stride - 1, :7]).mean()) * 1000)
            elif self.last is not None:
                change = actions[step % stride:stride, :7] - self.last[step % stride:stride, :7]
                self.calls.fix.append(float(np.abs(change).mean()) * 1000)
            self.last = actions
            return reply

        self.policy.client.infer = infer

    def run(self, task):
        self.policy.client.close()  # новое соединение на попытку: за время сброса сцены старое могло закрыться
        self.policy.reset()
        self.last, self.seed = None, task.cfg.seed
        while task.take_action_cnt < task.cfg.step_lim:
            self.policy.eval(task, task._get_observations())
            if task.eval_success or task.check_early_stop():
                break

    def close(self):
        if self.policy is not None:
            self.policy.close()


class TacForcing:
    """Чанк из 10 блоков по 5 действий, касание читается перед каждым блоком."""

    def __init__(self, args):
        self.args, self.calls, self.markers = args, Calls(), None
        sys.path.insert(0, str(args.src))
        self.config = yaml.safe_load((args.src / "configs" / "eval.yaml").read_text())
        self.instruction = importlib.import_module("tacforcing.config").TASKS[args.sf_task]
        # модели нужны свои библиотеки CUDA, а не те, что подключены для симулятора
        saved = {k: os.environ.get(k) for k in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")}
        os.environ.pop("LD_LIBRARY_PATH", None)
        os.environ["CUDA_VISIBLE_DEVICES"] = args.model_gpu
        t0 = time.perf_counter()
        try:
            client = importlib.import_module("simulation.client").policy_client
            self.context = client(args.model_python.absolute(), args.checkpoint, args.sf_task, args.tokenizer)
            self.ask = self.context.__enter__()
        finally:
            for key, value in saved.items():
                os.environ.pop(key, None)
                if value is not None:
                    os.environ[key] = value
        log(f"модель загружена за {time.perf_counter() - t0:.0f} с")

    def make_task(self):
        self.runner = importlib.import_module("simulation.runner")
        return self.runner.create_task(self.args.sf_task, self.config, self.args.out)

    def connect(self):
        config = UNIVTAC / "policy" / "guidedvtla" / f"{self.args.sf_task}.yml"
        path = yaml.safe_load(config.read_text())["bias_npz"] if config.exists() else None
        if not path:
            raise RuntimeError(f"нет эталона точек геля ({config}): поставьте и GuidedVTLA, scripts/install_slowfast_uv.sh")
        with np.load(path, allow_pickle=True) as z:
            self.markers = Markers({s: z[s] for s in ("left", "right")}, {s: z[f"init_ref_{s}"] for s in ("left", "right")})

    def predict(self, **request):
        slow = "head" in request
        if slow:
            self.touch_at_start = request["tactile"]
        elif self.args.touch == "frozen":
            request["tactile"] = self.touch_at_start
        t0 = time.perf_counter()
        actions = self.ask(**request)
        self.calls.ms["slow" if slow else "fast"].append((time.perf_counter() - t0) * 1000)
        return actions

    def run(self, task):
        while task.take_action_cnt < task.cfg.step_lim:
            self.runner.run_chunk(task, self.args.sf_task, self.predict)
            if task.eval_success or task.check_early_stop():
                break

    def close(self):
        self.context.__exit__(None, None, None)


def describe_first(task, out):
    """Что модель видит в первой попытке: формы, диапазоны, картинки."""
    import cv2

    obs = task._get_observations()
    for group, name, kind in (("observation", "head", "rgb"), ("observation", "wrist", "rgb"),
                              ("tactile", "left_tactile", "rgb_marker"), ("tactile", "right_tactile", "rgb_marker")):
        image = np.asarray(torch.as_tensor(obs[group][name][kind]).detach().cpu())
        log(f"кадр {name}: {image.shape} {image.dtype} {image.min()}..{image.max()}")
        if image.dtype != np.uint8:
            image = np.clip(image * (255 if image.max() <= 1 else 1), 0, 255).astype(np.uint8)
        cv2.imwrite(str(out / f"first_{name}.png"), np.ascontiguousarray(image[..., :3][..., ::-1]))
    joint = torch.as_tensor(obs["embodiment"]["joint"]).detach().cpu().numpy()
    log(f"суставы: {joint.shape} {np.round(joint, 3).tolist()}")


def check_pads(task):
    for side, finger in task._tactile_manager.tactiles.items():
        points = len(finger.attachment.attachment_points_idx)
        log(f"гелевая подушка {side}: {points} точек крепления")
        if not points:
            raise RuntimeError(f"подушка {side} не прикреплена к пальцу: захват работать не будет")


def attempt(task, runner, seed, instruction, first, out):
    row, t0 = {}, time.perf_counter()
    task.reset(seed=seed, instructions=[instruction])
    row["reset_s"] = round(time.perf_counter() - t0, 1)
    if not task.plan_success:
        task.clean_cache(result="error")
        return row | {"result": "plan_failed"}
    task.mean_steps = task.cfg.step_lim
    if first:
        try:
            describe_first(task, out)
        except Exception as error:  # только для журнала, попытке не мешает
            log(f"первый кадр не сохранён: {error!r}")
    t0 = time.perf_counter()
    runner.calls = Calls()
    runner.run(task)
    row["run_s"] = round(time.perf_counter() - t0, 1)
    row["result"] = "success" if task.eval_success else "failed"
    row["actions"] = int(task.take_action_cnt)
    row["ticks"] = row["actions"] * task.cfg.decimation
    row |= runner.calls.row()
    if runner.markers:
        row["rest_gap_px"], row["rest_typical_px"] = round(runner.markers.gap, 1), round(runner.markers.typical, 1)
    # почему попытка кончилась: досрочная остановка по правилу задачи и где предмет относительно цели
    row["early_stop"] = bool(task.metadata.get("early_stop"))
    if "inhand_bias" in task.metadata:
        row["slip_mm"] = round(1000 * float(task.metadata["inhand_bias"]), 1)
    if "rel_pose" in task.metadata:
        row["to_goal_mm"] = [round(1000 * float(v), 1) for v in task.metadata["rel_pose"][:3]]
    task.clean_cache(result=row["result"])
    return row


def run_all(task, runner, args):
    """Попытки подряд, пока не наберётся нужное число. True — набралось."""
    if runner.markers:
        runner.markers.watch(task, args.out)
    results, current = args.out / "results.jsonl", args.out / "current_seed"
    common = {"model": args.sf_model, "touch": args.touch, "task": args.sf_task,
              "limit_ticks": task.cfg.step_lim * task.cfg.decimation}

    def save(seed, row):
        with results.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(common | {"seed": seed} | row, ensure_ascii=False) + "\n")
        current.unlink(missing_ok=True)

    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    seen = {row["seed"] for row in rows}
    if current.exists() and (seed := int(current.read_text())) not in seen:
        save(seed, {"result": "crash"})  # на этой сцене симулятор упал в прошлый раз
        seen.add(seed)
    good = [row["result"] for row in rows if row["result"] in COUNTED]
    errors, first = 0, True
    for seed in range(args.start_seed, args.start_seed + 2 * args.episodes):
        if len(good) >= args.episodes:
            break
        if seed in seen:
            continue
        current.write_text(str(seed))
        try:
            row = attempt(task, runner, seed, getattr(runner, "instruction", "Empty"), first, args.out)
            errors, first = 0, False
        except Exception as error:
            log(f"seed {seed}: ошибка\n{traceback.format_exc()}")
            row, errors = {"result": "error", "error": repr(error)[:300]}, errors + 1
            try:
                task.clean_cache(result="error")
            except Exception:
                log(traceback.format_exc())
        save(seed, row)
        if row["result"] in COUNTED:
            good.append(row["result"])
            if len(good) == 1:
                used = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
                                      capture_output=True, text=True, check=False).stdout.strip()
                log(f"память карты: {used}")
        log(f"seed {seed}: {row['result']}, успехов {good.count('success')}/{len(good)} | "
            + " ".join(f"{k}={v}" for k, v in row.items() if k not in ("result", "error") and v is not None))
        if errors >= MAX_ERRORS_IN_ROW:
            log(f"{errors} ошибки подряд, останавливаюсь")
            break
    return len(good) >= args.episodes


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sf_model", required=True, choices=("guided", "tacforcing"))
    parser.add_argument("--sf_task", required=True)
    parser.add_argument("--touch", required=True, choices=("live", "frozen"))
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--start_seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=9160)
    parser.add_argument("--src", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--model_python", type=Path)
    parser.add_argument("--model_gpu", default="0")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras, args.headless, args.livestream = True, True, 0
    return args


def main():
    args = parse_args()
    sys.argv = sys.argv[:1]  # Kit читает sys.argv сам, наши ключи ему не нужны
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(UNIVTAC)]
    runner = {"guided": Guided, "tacforcing": TacForcing}[args.sf_model](args)
    done = False
    try:
        AppLauncher(args)
        t0 = time.perf_counter()
        task = runner.make_task()
        cfg = task.cfg
        log(f"сцена {args.sf_task} за {time.perf_counter() - t0:.0f} с: модель {args.sf_model}, касание {args.touch}, "
            f"лимит {cfg.step_lim} действий × {cfg.decimation} такт. = {cfg.step_lim * cfg.decimation * cfg.sim.dt:.1f} с симуляции")
        check_pads(task)
        runner.connect()
        done = run_all(task, runner, args)
    except BaseException:
        log(traceback.format_exc())
    finally:
        try:
            runner.close()
        except Exception:
            log(traceback.format_exc())
        log("готово" if done else "не всё выполнено")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if done else 1)  # обычное закрытие Kit может зависнуть, а результаты уже записаны


if __name__ == "__main__":
    main()
