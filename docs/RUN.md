# Запуск N0-VTLA в UniVTAC (Insert Hole) на машине для расчётов

Все пути ниже — от корня клона `tactile-vla` на сервере.

## 0. Требования к машине

- Ubuntu 22.04, драйвер NVIDIA ≥ 550, **uv** (conda не нужна, sudo не нужен — кроме gcc/g++/make, если их нет).
- GPU: официально RTX (4090 / A6000 / L4 / L40S). Наша A100-80GB с драйвером 550 тоже рендерит камеры (шаг 0.5 → `VERDICT: OK`), но только с обходом дубля Vulkan ICD — см. `scripts/univtac_env.sh`.
- Память: Isaac Sim + модель на одной карте — ориентир от 24 ГБ; на 80 ГБ хватает.
- Диск: ~100 ГБ (Isaac Sim ~15, CUDA toolkit ~8, vcpkg и сборки ~10, модель ~15 + чекпойнт 8).

```bash
git clone <url этого репозитория> tactile-vla && cd tactile-vla
bash scripts/setup_server.sh        # клоны в external/, симлинк адаптера, проверка окружения
```

## 0.5. Проверка рендера камер (обязательно на A100/H100)

Без sudo и conda: ставит uv (если нет), venv `external/venvs/univtac` с torch и isaacsim теми же версиями, что и `install.sh`, и рендерит один кадр:

```bash
bash scripts/rtx_smoke.sh 2>&1 | tee runs/rtx_smoke.log
git add runs && git commit -m "run: rtx smoke" && git push
```

Смотреть строку `[RTXCHECK] VERDICT`. `FAIL` — симулятор на этой GPU не поедет, дальше шаг 1 не делать. Полный лог Kit — `runs/rtx_check.log`.

Любой запуск Isaac Sim/UniVTAC на этой машине делать после `source scripts/univtac_env.sh`: там обход дубля Vulkan ICD (без него Kit падает с `Failed to create any GPU devices`) и путь к докачанной libGLU.

Если упало раньше вердикта (`Failed to create any GPU devices`, segfault) — диагностика Vulkan, тоже без sudo:

```bash
bash scripts/vk_diag.sh 2>&1 | tee runs/vk_diag.log
```

Смотреть строки `[VKPROBE]`: есть ли graphics-очередь, расширения ray tracing и `RESULT: DEVICE_OK`. Скрипт отдельно пробует каждый `nvidia_icd.json` (обход ошибки «Multiple ICDs»), и если какой-то из них сработал, повторяет тест камеры с ним.

## 1. Симулятор UniVTAC (uv-venv `external/venvs/univtac`, Python 3.10)

uv-вариант `UniVTAC/scripts/install.sh`: без conda и sudo, по шагам, повтор безопасен. Долго (libuipc собирается 30–60 мин) — запускать в tmux:

```bash
bash scripts/install_univtac_uv.sh preflight 2>&1 | tee runs/install_preflight.log   # сначала только проверка, ~10 с
bash scripts/install_univtac_uv.sh 2>&1 | tee runs/install_univtac.log
```

Шаги: `preflight tools cuda base isaaclab curobo tacex uipc extras verify`; упавший шаг можно перезапустить отдельно (`bash scripts/install_univtac_uv.sh uipc`). Отличия от оригинала: CUDA 12.4 ставится runfile-ом в `external/cuda-12.4` (вместо conda `cuda-toolkit`), vcpkg — в `external/vcpkg` (вместо `~/Toolchain` и правки `~/.bashrc`), Isaac Lab ставится напрямую (`isaaclab.sh -i` переставил бы torch на 2.7.0), torch и numpy закреплены constraints-файлом.

Проверка в симуляторе — эксперт собирает 1 эпизод `insert_hole` (Isaac Lab + камеры + TacEx/uipc + cuRobo) и печатает структуру HDF5 (сверка ключей наблюдения для адаптера):

```bash
bash scripts/smoke_univtac.sh 2>&1 | tee runs/smoke_univtac.log
```

## 2. Модель N0-VTLA (uv-venv `external/venvs/vtla`, Python 3.11)

Не зависит от шага 1 — можно запускать параллельно во втором окне tmux:

```bash
bash scripts/install_n0vtla_uv.sh 2>&1 | tee runs/install_n0vtla.log
```

Шаги: `venv deps patch dinov2 ckpt check` (patch — копия `transformers_replace` поверх transformers в venv; check — `gate_c_check.py`).

## 3. Прогон одной командой (рекомендуется)

```bash
git pull && bash scripts/eval_n0vtla.sh 2>&1 | tee runs/eval.log
```

Поднимает сервер модели в фоне, ждёт порт, гоняет `N` (5) эпизодов `insert_hole` через `pystack_run.py` с исправлениями физики для GelSight Mini (`N0VTLA_SCENE_QUERY=1 N0VTLA_ATTACH_SNAP=1 N0VTLA_UIPC_CONTACT=d_hat=0.0002` — без них гелевые подушки не держатся на пальцах, см. JOURNAL 2026-12-21), гасит сервер и вызывает `collect_logs.sh`. Параметры: `N=20`, `SERVER_GPU=1 SIM_GPU=0` (развести по картам при OOM); остальное — в шапке скрипта (тип тактильного кадра — `tactile_type` в `adapters/N0VTLA/deploy.yml`). Сравнить с «чистым» UniVTAC: `NO_FIX=1`.

## 3а. Прогон вручную — два окна tmux

Окно 1, сервер политики (лог пишется в `runs/server.log`):

```bash
source external/venvs/vtla/bin/activate && cd external/N0-VTLA
export N0VTLA_DATA_HOME="$PWD/models" HF_HOME="$PWD/models/huggingface"
VTLA_ASSET_ID=n0_insert_hole_norm python scripts/serve_zmq.py \
  --config sim_single_arm_tactile \
  --ckpt checkpoints/n0_VTLA_insert_hole \
  --addr "tcp://*:5557" --default-prompt "insert hole" 2>&1 | tee ../../runs/server.log
```

Дождаться в логе списка tactile views (должно быть 2) и action horizon 50.

Окно 2, симулятор (сначала 5 эпизодов):

```bash
source scripts/univtac_env.sh && cd external/UniVTAC
export N0VTLA_NO_LIVESTREAM=1 N0VTLA_SCENE_QUERY=1 N0VTLA_ATTACH_SNAP=1 N0VTLA_UIPC_CONTACT=d_hat=0.0002
CUDA_VISIBLE_DEVICES=0 python ../../scripts/pystack_run.py scripts/eval_policy.py insert_hole demo N0VTLA/deploy \
  --total_num 5 --start_seed 1000000 --max_seed 1000009 \
  2>&1 | tee ../../runs/sim.log
```

## 3б. Slow-fast модели GuidedVTLA и TacForcing
Установка `scripts/install_slowfast_uv.sh`, прогон `scripts/run_univtac_slowfast.sh`. Команды и пояснения — в конце `docs/UNIVTAC_SOTA.md`.

## 4. Передать результат

```bash
bash scripts/collect_logs.sh insert_hole_5ep
git add runs && git commit -m "run: insert_hole_5ep" && git push
```

Скрипт кладёт в `runs/<время>_<метка>/`: `env.txt` (версии, GPU), `log.log` из UniVTAC, `adapter.log` (строки `[N0VTLA]`), `server.log`, `sim.log`, `first_obs/*.png` (что видит модель на первом шаге), список видео. Сами видео лежат в `external/UniVTAC/eval_result/N0VTLA/insert_hole/deploy/<время>/video/` — если нужно, пришлите одно отдельно.

Если упало раньше, чем дошло до прогона, — достаточно прислать в чат хвост ошибки (последние ~50 строк).

## Если что-то не так

| Симптом | Что проверить |
|---|---|
| `did not answer in 60000 ms` | Сервер не поднят / другой порт; первый запрос может быть долгим — увеличить `request_timeout_ms` |
| Рука доезжает, но захват не сжимается | Должен исполняться весь чанк (50 шагов): `exec_steps: null` |
| Успех сильно ниже статьи | Попробовать `tactile_type: rgb` в `adapters/N0VTLA/deploy.yml` |
| OOM на GPU | Развести по картам (`CUDA_VISIBLE_DEVICES`) или сервер модели на другую машину (`server_addr` в deploy.yml) |
| Isaac Sim падает на старте | Не подключён `scripts/univtac_env.sh` (дубль Vulkan ICD); иначе `scripts/vk_diag.sh` |
| Старт сцены идёт десятки минут, `Failed to read texture file https://omniverse-content-production...` | S3 с ассетами Isaac недоступен/медленный — каждая текстура ждёт таймаут; см. JOURNAL 2026-11-28 |
