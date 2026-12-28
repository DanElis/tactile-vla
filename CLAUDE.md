# N0-VTLA × UniVTAC: рабочий контекст

Перенесено из чата claude.ai (анализ мультимодальных/тактильных VLA). Пользователь пишет по-русски — отвечать по-русски.

## Как устроена работа
- **Здесь (Windows, без GPU)** — только код и документы. Ничего тяжёлого локально не запускать: Isaac Sim и модель здесь не встанут. Любое обучение, даже маленькое на процессоре, и прогоны — тоже только на сервере (пользователь, 2026-12-27): здесь писать код и давать команды.
- **Расчёты — на отдельной Linux-машине с GPU**, её запускает пользователь сам. Код туда попадает через git (`git pull`), результаты возвращаются через git в `runs/` или вставкой логов в чат.
- Значит, каждый шаг должен быть таким, чтобы пользователь мог его выполнить одной-двумя командами, а вывод был информативным с первого раза: в коде логировать то, что понадобится при разборе (форматы, формы тензоров, тайминги), с префиксом `[N0VTLA]`.
- **Окружения — через uv, не conda** (пожелание пользователя). venv-ы на сервере кладём в `external/venvs/<имя>`. `UniVTAC/scripts/install.sh` завязан на conda, вместо него — `scripts/install_univtac_uv.sh` (по шагам, без sudo; CUDA 12.4 runfile в `external/cuda-12.4`, vcpkg в `external/vcpkg`). Модель — `scripts/install_n0vtla_uv.sh` (venv `external/venvs/vtla`). Перед любым запуском Isaac Sim/UniVTAC — `source scripts/univtac_env.sh`. UniVTAC через `install_univtac_uv.sh` на сервере установлен (2026-11-29); модель через `install_n0vtla_uv.sh` тоже (2026-12-05, GATE_C PASS). Ассеты TacEx в UniVTAC — указатели LFS без .gitattributes: качать `install_univtac_uv.sh lfs`.
- На сервере, похоже, нет прямого интернета (apt через внутреннее зеркало), S3 с ассетами Isaac отвечает таймаутами по ~20 мин — см. JOURNAL.
- Пришедшие прогоны лежат в `runs/<время>_<метка>/` (см. `scripts/collect_logs.sh`). Выводы по прогонам записывать в `docs/JOURNAL.md`.

- **Не подгонять опыт вручную** (пользователь, 2026-12-28): никаких своих игрушечных миров и придуманных признаков под метод. Готовые чужие данные или бенчмарк, настоящие изображения, один код и одни настройки на все задачи, проверка на отложенных задачах.

## Структура репозитория
- `adapters/N0VTLA/` — адаптер UniVTAC → сервер N0-VTLA. На сервере симлинкается в `external/UniVTAC/policy/N0VTLA`.
- `scripts/setup_server.sh` — клонирует UniVTAC и N0-VTLA в `external/` (в .gitignore), делает симлинк, проверяет окружение.
- `scripts/collect_logs.sh` — собирает результаты прогона в `runs/`.
- `scripts/experiments.sh` — серия экспериментов (чанк, скорость, трение, шум, сдвиг), `scripts/summarize_runs.py` — таблица; `scripts/explain_failures.py 20-n16` — причины неудач и видео в `runs/videos-*/`; описание в `docs/EXPERIMENTS.md`.
- `docs/RELATED_WORK.md` — обзор: пользуются ли силовые/тактильные VLA силой, противоречия ForceBench и ForceLab, предлагаемая тема статьи и первый опыт (2026-12-26).
- `docs/HYPOTHESIS.md` — отложенная гипотеза (модель заранее готовит планы под разные ощущения, выбор по датчику), черновик 2026-12-26: пользователь отклонил как слишком похожую на адаптивный чанкинг и асинхронный вызов, опыты не запускались. Прежняя, про возраст силы, тоже отложена: `docs/HYPOTHESIS_force_age.md`. Темы статьи пока нет.
- `docs/UNIVTAC_SOTA.md` — кто и сколько набрал на UniVTAC, насколько числа сходятся между статьями (в среднем ±10 п.п., по отдельным задачам нет), slow-fast на нём: отобраны GuidedVTLA и TacForcing (готовые веса, причины и план — в конце файла). На сервере с 2026-12-27 работают обе (N=20 со старой разметкой точек: GuidedVTLA 19/20, TacForcing 6/20 при 69 в статье; повтор с перенесёнными точками ещё нужен). Обе модели сделаны под старый UniVTAC, где сетка точек геля повёрнута на 2° и сдвинута на 7–10 px; скрипт переносит точки (`Markers.place`), на сервере перенос ещё не запускался. Открыто: быстрая ветка GuidedVTLA меняет действия всего на ~0.1 мрад (JOURNAL 2026-12-27): установка `scripts/install_slowfast_uv.sh` (venv `external/venvs/guidedvtla` и `external/venvs/tacforcing`), прогон `scripts/run_univtac_slowfast.sh` (N, MODELS, TOUCH="live frozen", TASK), цикл попыток `scripts/slowfast_eval.py`, сводка `scripts/summarize_slowfast.py`.
- `docs/BENCHMARKS.md` — все бенчмарки, запас и датасеты. UniVTAC для «поднять средний успех» закрыт (93.0); кандидат с касанием — OpenViTac (лучшая 77.1), у нас не ставился, подводные камни там же.
- `docs/TACTILE_100.md` — 100 случайных тактильных статей за полгода: где проверяли (90 — свой робот, 23 — UniVTAC), на чём обучали, метрики.
- `docs/TACTILE_ACCEPTED.md` — все 118 принятых статей с касанием (CoRL, RSS, IROS, ICRA 2026): 109 с реальным роботом, публичный бенчмарк у 13, медиана 20 попыток.
- `docs/TACTILE_MAP.md` — карта 209 статей: какие проблемы решают, приёмы, где касание помогает и где вредит, малозанятые места (первое: проверка на ощупь, получилось ли, и повтор). Тему пользователь ещё не выбрал.
- `docs/PREDICTION.md` — обзор «предсказать ближайшее будущее и сверить с касанием» (идея пользователя 2026-12-27): в общем виде занято (TacPAC, ReTouch, MXI-ReTac, OmniVTA), возможные узкие места и первая проверка; тема не выбрана.
- `docs/TASK_touch_distribution.md` — **текущая идея пользователя, начинать отсюда**: распределение ожидаемого касания, медленная и быстрая ветки, что не решено. Исходное задание с формулами и тестами без правок — `docs/TASK_touch_distribution_original.md` (его раздел 9, своя симуляция, отменён). Части идеи молча не убирать и не заменять.
- `vtla_touch/` — модель предсказывает несколько исходов касания с вероятностями (2026-12-27). **Своя игрушечная симуляция отклонена пользователем 2026-12-28 как ручная подгонка, которая не переносится на другие задачи: этапы 2–3 на ней не делать, числа этапа 1 доводом не считать** (`vtla_touch/reports/stage_1.md`). Пригодны общие части: `losses.py`, `metrics.py`, голова со смесью в `model/slow.py`. На чём проверять, пользователь ещё не решил.
- `docs/RUN.md` — пошаговая установка и запуск на сервере. `docs/JOURNAL.md` — журнал прогонов.
- **ForceBench + ForceVLA (текущая линия с 2026-12-22; на сервере работает с 2026-12-25, weight_sort 84/200 = 42% при 35.5% в статье, разница незначима; на обучающих сценах 77/200, с постоянной силой вместо датчика 83/200 — ни запоминания, ни пользы датчика не видно)**: `docs/FORCEBENCH.md`. Установка `scripts/install_forcebench_uv.sh` (venv `external/venvs/forcebench` py3.12 Isaac Sim 6.0.1 и `external/venvs/forcevla` py3.11 jax), прогон `scripts/run_forcebench_forcevla.sh`, сводка `scripts/summarize_forcebench.py`; окружение `source scripts/forcebench_env.sh` (не смешивать с univtac_env.sh). A100 с драйвером 550 подходит (проверено). Веса остальных 6 задач качаются отдельно (~74 ГБ). Slow-fast там никто не запускал; отобраны LIFT и ImplicitRDP (причины и план — в конце `docs/FORCEBENCH.md`), ждём решения пользователя, кода нет.
- Внешние репозитории: UniVTAC (github.com/univtac/UniVTAC) — Isaac Sim 4.5 + Isaac Lab 2.1.1 + локальный TacEx + cuRobo, env `UniVTAC`, py3.10, torch 2.5.1; N0-VTLA (github.com/neoteai/N0-VTLA) — env `vtla`, py3.11, патченный transformers. Локально их исходников нет: если нужно свериться с их кодом — смотреть на GitHub или просить пользователя прислать файл.

## Цель
1. Запустить готовую политику `n0_VTLA_insert_hole` в UniVTAC (задача `insert_hole`), получить % успеха и видео.
2. Потом — остальные 7 задач UniVTAC (дообучение из `NeoteAI/n0-vtla-base`).
3. Отдельная линия интересов: ForceVLA (6D сила, на базе π0) — github.com/ft-robotic/ForceVLA.

## Почему адаптер
Окружения несовместимы (py3.10/torch2.5.1 vs py3.11 + патченный transformers), поэтому модель живёт отдельным процессом `N0-VTLA/scripts/serve_zmq.py` (ZMQ REP + msgpack), а UniVTAC ждёт класс `policy/<Name>/deploy_policy.py:Policy` с `eval(task, observation)`. Адаптер:
- маппит `observation["observation"]["head"|"wrist"]["rgb"]` → `observation/image`, `observation/wrist_image`; `observation["tactile"]["left_tactile"|"right_tactile"][tactile_type]` → `observation/left_tactile`, `observation/right_tactile`; `embodiment.joint[:8]` → `state`; картинки шлёт PNG в нативном разрешении (сервер сам делает letterbox до 224);
- исполняет ВЕСЬ чанк из 50 действий (иначе не закрывается гриппер — см. docstring serve_zmq.py), действия — абсолютные qpos;
- шлёт `{"cmd":"reset"}` в начале эпизода (сброс тактильного baseline tac_0);
- при `debug: true` печатает структуру первого наблюдения и по строке на каждый чанк; `dump_first_obs_dir` сохраняет PNG первого кадра.
Сервер отдаёт уже абсолютные qpos (AbsoluteActions в конфиге). Работает на реальном симуляторе: первый прогон 2026-12-22, insert_hole 3/5 (`bash scripts/eval_n0vtla.sh`).

## Открытые вопросы / риски
- **Обязательные флаги для UniVTAC с GelSight Mini** (через `scripts/pystack_run.py`, т.е. smoke_univtac.sh): `N0VTLA_SCENE_QUERY=1 N0VTLA_ATTACH_SNAP=1 N0VTLA_UIPC_CONTACT=d_hat=0.0002`. Без них гелевые подушки не прикреплены к пальцам (падают на стол), захват ничего не поднимает, тактиль — артефакт. С ними эксперт insert_hole успешен (2026-12-21, JOURNAL). Для eval политики эти патчи тоже нужны — eval_policy.py запускать через pystack_run.py.
- **Тип тактильного кадра** в обучении не задокументирован. Берём `rgb_marker`: его же авторы N0-VTLA указывают для Lift Can (docs/LIFT_CAN_REPRODUCTION.md). Если успех сильно ниже статьи — попробовать `rgb`.
- **GPU**: официально нужны RT-ядра (RTX 4090 / A6000 / L4 / L40S). На нашей A100 (драйвер 550) Vulkan отдаёт ray tracing-расширения и создаёт устройство — пробуем; обязательно `source scripts/univtac_env.sh` (дубль Vulkan ICD в ~/.local/share). Ход проверки — в `docs/JOURNAL.md`. Модель + симулятор ~24 ГБ+, при OOM развести на две карты.
- **Камеры на A100 зернистые** (нет DLSS-RR, UniVTAC issue #16), модель видит этот шум. Лечение проверено 2026-12-22: `N0VTLA_RENDER=n16` (16 сэмплов, DL-шумодав выключен) — картинка чистая; варианты q* остаются зернистыми. Сравнение: `docs/img/render_*.png`. По умолчанию не включён, задавать явно.
- **Headless обязателен**: без него Kit грузит GUI-experience и на Play виснет в `omni.usdphysicsui` (100% CPU в `SimulationContext.play()`). `scripts/univtac_env.sh` ставит `HEADLESS=1` (Isaac Lab читает его из окружения). `collect_data.py` сам headless не включает (только при `render_frequency: 0`).
- Диагностика зависаний без ptrace: `scripts/pystack_run.py` (стеки Python), `PYSPY=1 bash scripts/smoke_univtac.sh` (нативный профиль с именами библиотек), `scripts/hang_bisect.sh`.
- `scripts/eval_policy.py` принудительно ставит `livestream=2` → AppLauncher грузит GUI-experience (`isaaclab.python.rendering.kit`) даже при HEADLESS=1, т.е. риск того же зависания на Play. Поэтому `N0VTLA_NO_LIVESTREAM=1` (патч в pystack_run.py; `eval_n0vtla.sh` ставит сам). Видео в `eval_result/N0VTLA/insert_hole/deploy/<time>/video/`, итоги в `log.log`.
- Эпизод с исключением eval_policy.py не засчитывает и идёт на следующий seed бесконечно — всегда задавать `--max_seed`.
- **Форк авторов N0-VTLA: github.com/anlorla/UniVTAC, ветка `NeoSim`** — на нём они и меряли. Там тот же диагноз (scene query «слепой» → подушки падают) и свой обход (геометрический выбор вершин в uipc_attachments.py), `d_hat=0.0005`, `insert_hole.py` совпадает с нашим. Сенсор — GelSight Mini (другие UniVTAC пока не поддерживает).
- `eval_policy.sh` не пробрасывает `--total_num` (по умолчанию 100) — вызывать `python scripts/eval_policy.py ... --total_num 5` напрямую.
- **NeoSim опубликован** (проверено 2026-12-22): задачи — в форке anlorla/UniVTAC@NeoSim (`envs/dual_*.py`, grasp_chip, insert_USB, phone_socket_replug, pour_ball), ассеты — HF datasets `NeoteAIEmbodied/NeoSim-Assets`. У нас не запускался.
- **Готовые чекпойнты** (HF, `NeoteAIEmbodied/…`, по ~8.3 ГБ): `n0_VTLA_univtac_single8` — одна политика на все 8 задач UniVTAC, дообучать не нужно; `n0_VTLA_{grasp_chip,insert_USB,pour_ball,phone_socket_replug,dual_bowl_place_stack}` — NeoSim. single8 требует `VTLA_ASSET_ID=univtac_single8_joint_norm` и `VTLA_BLANK_BASELINE_DIR=<ckpt>/assets/tactile_baseline` (в логе сервера должно быть `using FIXED blank tactile baseline`), промпты — дословно из карточки. Их цифры сняты на форке 695a22d, не на нашем UniVTAC 0dafa10.
- По карточке single8, бенчмарк не доказывает пользу касания: разброс объектов ±2–5 мм, политика без камер и тактиля тоже может набрать высокий балл.

## Ориентиры из статьи N0-VTLA (arXiv 2607.23782)
UniVTAC (8 задач): N0-VTLA 83.1% в среднем, лучший внешний бейзлайн InternVLA-A1 67.1%. NeoSim (12): 50.8% vs π0.5 45.8%. NeoReal (9, реальный робот): 47.2% vs π0.5 29.4%.
Идея модели: предиктор превращает тактиль (DINOv2(tac_t − tac_0)) в латентные токены — прогноз изменения касания на следующий чанк; action expert видит только их, сырой тактиль не идёт ни в VLM-префикс, ни в expert. Обучение в 3 стадии + offline RL ALTER.

## Следующие шаги после Insert Hole
- Сверить % с таблицей статьи; при расхождении — `tactile_type`, затем `scripts/probe_z_tactile_dependence.py` / `docs/TACTILE_CAUSAL_PROBE.md` в N0-VTLA (читает ли латент тактиль).
- Остальные задачи: сгенерировать данные в UniVTAC (`collect_data.sh`, данные также на modelscope `byml2024/UniVTAC`), сконвертировать в LeRobot-схему N0-VTLA (`scripts/convert_canonical_data.py`, колонки top/wrist_l + tactile_a/b, joint actions), посчитать norm stats, дообучить `sim_single_arm_tactile` из `VTLA_PRETRAINED_CHECKPOINT=n0-vtla-base` (~20k шагов, `docs/POST_TRAINING.md`).
