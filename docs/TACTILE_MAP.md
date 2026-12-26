# Карта тактильных работ: проблемы, приёмы, свободные места (2026-12-26)

**На чём построено.** 118 принятых статей (`docs/TACTILE_ACCEPTED.md`) и 100 препринтов (`docs/TACTILE_100.md`), без повторов 209. Каждой вручную дана одна главная проблема по названию и началу аннотации, поэтому границы между строками условны. Частота задач посчитана по 186 доступным текстам. Малозанятые места дополнительно проверены поиском; это первый проход, а не полный обзор.

## Какую проблему решают

| Проблема | Всего | Принятые | Препринты |
|---|---|---|---|
| Подмешать касание так, чтобы модель им пользовалась | 29 | 16 | 13 |
| Предсказать, каким будет касание дальше | 25 | 6 | 19 |
| Где взять данные: перчатки, ручные захваты, перенос с человека | 25 | 14 | 11 |
| Сила хвата: не уронить и не раздавить | 21 | 17 | 4 |
| Сложная работа кистью и инструментом | 19 | 13 | 6 |
| Симуляция касания и перенос на робота | 12 | 8 | 4 |
| Быстро поправить движение по касанию | 12 | 4 | 8 |
| Вставка, сборка, разборка | 11 | 10 | 1 |
| Бенчмарки и сравнения | 10 | 1 | 9 |
| Датчики и захваты | 8 | 7 | 1 |
| Касание всем телом или рукой, робот на ногах | 7 | 5 | 2 |
| Обойтись без датчика при работе | 7 | 2 | 5 |
| Узнать на ощупь то, чего не видно: поиск, свойства, количество | 6 | 5 | 1 |
| Разные датчики, одна модель | 4 | 3 | 1 |
| Готовые большие модели-агенты с касанием | 4 | 0 | 4 |
| Контакт с человеком | 3 | 2 | 1 |
| Прочее | 6 | 5 | 1 |

Предсказание касания растёт быстрее всего: 6 принятых против 19 препринтов.

<details><summary>Какие статьи куда попали</summary>

- **Подмешать касание так, чтобы модель им пользовалась:** MoSS, Visible Touch, MiTaS, VISTA (equivariant), MuSe, TacVLA, ResTacVLA, Multi-Modal Policy Consensus, SaTA, MLA, ADM-DP, Symmetry-Aware Fusion, ViTaS, Factorizing Diffusion Policies, TactileAloha, PoCoDP3, TacSpace, UViP, AM-TEC, SeeingTouch, TickTac, TacInno, 3DTouch, RATE, OccluDex, Fingertip Anchoring, TACIT, VT-MUSE, TAP-VLA
- **Предсказать, каким будет касание дальше:** DreamTacVLA, MDF++, DeCAL, Contact-Grounded Policy, ViTacFormer, Touch Dreaming, EvoTac-VLA, Contact-WAM, BAT-WAM, VT Diffusion Policy, Physical Canvas, PhysWord, ILA, ForeTac, Dexterous Tactile WM, DexTacWAM, ForeTac-VLA, DexTouch-WM, TacSushi, HiTac-WAM, TacWAM, N0-TWAM, N0-VTLA, ViTacWorld, Rep.-Aligned Grounding
- **Где взять данные: перчатки, ручные захваты, перенос с человека:** Dex-X, RealDexUMI, AdvDex, ControlTac, TactAlign, DexViTac, DexFIT, DexTact, DEXOP, HaptiLink, FreeTacMan, Grasp Like Humans, DexGrasp Copilot, OCRA, TouchHub, Ego2Real, Tacinf, TouchBridge, Spark-0, TacClaw-Infinity, TacOT, Unified VTA, VisTacAlign, PolyUMI, Touch2Robot
- **Сила хвата: не уронить и не раздавить:** How Firm Should a Grasp Be, Better Curriculum, Friction Estimation, MG-VTLA, Hierarchical Reactive Grasping, TactileReflex, MrGrasp, HeteroTac-Lift, Force-Aware Humanoid, FARM, Tracing Energy Flow, FORTE, CoorGrasp, DexFruit, High-Bandwidth Reactive Control, Reactive Slip Control, Shear-Based Grasp Control, TACT, VTLA-RL, ContactPolicy, HACo
- **Сложная работа кистью и инструментом:** WM-Craftnet, DexNinja, ADEPT, Touch2Trace, DexFLEX, Semantic Contact Fields, Articulated Tools, MoDE-VLA, TaSA, Few-Shot Tool Use, Flow Before Imitation, ViTac-Tracing, In-Hand Writing, FAKP, TacMimic, DexTacHIL-RL, M-TaSA, SwapBot, Blind Baoding
- **Симуляция касания и перенос на робота:** TacCoRL, Blind Dexterous Grasping, PTLD, HydroShear, ETac, Magnet Sensor Sim2Real, Imperfect Simulations, ConTact, Friction-Cone Wrench, TactileLab, PneuTac, SBLR
- **Быстро поправить движение по касанию:** OmniTacTune, ViTaL, T-Rex, TouchGuide, GuidedVTLA, SageVLA-D0, RT2C, MXI-ReTac, TF2-Steering, ViTaR, ReTouch, TouchWorld
- **Вставка, сборка, разборка:** CoStream, PACE, PHASE, From Reach to Insert, Peg-Out-Of-Hole, CONTACT (disassembly), Touch2Insert, Tactile Memory, TranTac, CG-THWM, TACMI
- **Бенчмарки и сравнения:** UniVTAC (сам бенчмарк), DexGauge, RoboTouch, ViTacLab, Evaluating TFMs, OpenViTac, TACTIC (encoders), When Does Touch Matter, SoftVTBench, TactiDex
- **Датчики и захваты:** FingerEye, VTAP Gripper, Multi-Modal Fingertip, FruitTouch, Tactile Sensor Configurations, SpikeATac, Tactile Rubbing Gripper, Which Taxels
- **Касание всем телом или рукой, робот на ногах:** TAC-LOCO, WT-UMI, TACTIC (whole-arm), Tactile Quadruped Loco-Manipulation, Deformable Cluster, Uni-VLaT, TWINS
- **Обойтись без датчика при работе:** HapticVLA, ViTacGen, 4DTac, HapticWAM, ZeroTouch, VISTA (visual contact), TacImag
- **Узнать на ощупь то, чего не видно: поиск, свойства, количество:** Object-centric Tactile, QTac, No Need to Look, Separation of Small Objects, Tactile Hide and Seek, DexMem
- **Разные датчики, одна модель:** TactX, HTT, FTP-1, TaF-Foundation
- **Готовые большие модели-агенты с касанием:** ToaSt, TouchMem, Tactile In-Context, GPT-6 Astra
- **Контакт с человеком:** Close-Fitting Dressing, Built Different, TacHair
- **Прочее:** TacStyle, Latent WM Safety, TacEx (curiosity), Direct Tactile Servoing, Vi-TacMan, TaRL

</details>

## Общие приёмы
1. Касание подают в модель отдельным входом и включают только при контакте (TacVLA, ResTacVLA).
2. Модель учат предсказывать будущее касание вместе с действием (DreamTacVLA, Contact-WAM, TacWAM).
3. Медленная модель даёт план, быстрая поправляет его по касанию (T-Rex, OmniTacTune, RT2C, ViTaR).
4. Касание рисуют поверх картинки или в 3D, чтобы его поняла обычная зрительная модель (Visible Touch, SeeingTouch, 3DTouch).
5. Сила становится частью действия: модель говорит не только куда ехать, но и как сильно давить (FARM, HACo, ILA).
6. Данные собирают с людей перчаткой или ручным захватом (DexViTac, RealDexUMI, HaptiLink).
7. Учат в симуляции с подкреплением и переносят на робота (HydroShear, ADEPT, PTLD).
8. Касание нужно только при обучении, на работе хватает камеры (HapticVLA, ZeroTouch, HapticWAM).

## Где касание даёт много, а где нет
Сравнение внутри одной статьи, успех в %.

| Случай | Без касания | С касанием | Источник |
|---|---|---|---|
| Вести провод пальцами, без камеры | 0 | 93 | Touch2Trace |
| То же, с камерой | 67 | 100 | Touch2Trace |
| Вставка с зазором 0.1 мм | 0 (ACT) | 80 (весь метод PACE) | PACE |
| Сортировка по весу | 30 | 90 | OCRA |
| Сортировка по фактуре | 30 | 90 | OCRA |
| Взять виноградину | 0 | 85 (сила как часть действия) | FARM |
| Захват в тесноте, три условия | 40 | 100 | When Does Touch Matter, 15 попыток |
| Захват на открытом столе | 80 | 80 | When Does Touch Matter, 5 попыток |
| Поднять бутылку / банку в UniVTAC | 97 / 72 уже без касания | — | FTP-1 |

**Простое добавление касания может навредить:** TacVLA 65 → 60, ResTacVLA (лампочка) 28 → 16, FARM (растение) 85 → 65, CONTACT хуже на трёх задачах робота из пяти (картинка касания).

**Правило:** касание окупается, когда контакт закрыт от камеры, допуск меньше ошибки камеры, свойство в принципе не видно (вес, фактура) или нужно точно дозировать силу. Если предмет на виду и задача прощает ошибки, пользы почти нет.

## Какие задачи берут
Число текстов из 186, где слова задачи встречаются не меньше 8 раз. Это грубая мера.

| Задача | Текстов |
|---|---|
| Вставка и сборка | 81 |
| Хрупкое, не раздавить | 23 |
| Закручивание | 20 |
| Протирка, письмо по доске | 18 |
| Вращение в руке | 12 |
| Сыпучее и жидкость | 9 |
| Контакт с человеком | 8 |
| Инструменты | 7 |
| Вес, мягкость, материал на ощупь | 5 |
| Поиск вслепую (сумка, ящик, полка) | 5 |
| Липкое, отклеивание | 5 |
| Провод, ткань, верёвка | 4 |
| Разборка, вытаскивание | 2 |
| Несколько предметов сразу | 2 |
| Двери и ящики | 1 |
| Заметить ошибку и исправить | 0 |
| Слои и страницы | 0 |

## Малозанятые места

### 1. Робот на ощупь проверяет, получилось ли, и пробует снова (рекомендую)
- **Почему касание:** камера не видит, дошёл ли разъём до конца, пуст ли захват, не застряла ли деталь.
- **Кто уже там:** CoTacWAM [2611.34117](https://arxiv.org/abs/2611.34117) (повторы подняли вставку с 50 до 80, протирку с 80 до 100; детектор обучен отдельно, повторы на двух задачах), FoRe [2611.27011](https://arxiv.org/abs/2611.27011) (пустой захват, по силе), MAIA [2610.21686](https://arxiv.org/abs/2610.21686) (предвидит сбой по камере и силе, 52.6 → 61.5; набор CRIA, 2852 записи, 18 задач), Tacmi [2612.05625](https://arxiv.org/abs/2612.05625) (касанием выбирает лучшее из предложенных действий, 65.6 → 84.4).
- **Занятость:** ни в одном из 186 текстов слова про обнаружение сбоя и повтор не встречаются часто (от 8 раз). Близкое из нашей выборки: Tacmi и HeteroTac-Lift (IROS 2026: касание решает, можно ли поднимать; видна только аннотация). Все четыре работы выше вышли в октябре–декабре 2026, место быстро заполняется.
- **Проверка:** можно начать в симуляции, она сама знает, удалась ли попытка.

### 2. Достать предмет вслепую: сумка, коробка, полка
- **Кто уже там:** THING [2612.09138](https://arxiv.org/abs/2612.09138) (без вида на предмет 21 модель падает ниже 3, касание возвращает 47–70% прежнего успеха; симуляция, предварительно), TacVLA (предмет в коробке), No Need to Look, Tactile Hide and Seek, TactoFind [2303.13482](https://arxiv.org/abs/2303.13482) (2023).
- **Минус:** готового бенчмарка нет, нужна своя сцена.

### 3. Вытащить застрявшее, разобрать
- **Кто уже там:** CONTACT (защёлка на роботе: 15 → 55), TacVLA, задача pull_out_key в UniVTAC.
- **Минус:** тема узкая, похожа на прикладную.

### Уже теснее или труднее, чем кажется
- **Вес, мягкость, содержимое на ощупь:** Object-centric Tactile (CoRL 2026), ROMA [2610.06955](https://arxiv.org/abs/2610.06955), Touch to Trust [2612.27750](https://arxiv.org/abs/2612.27750). Наш опыт с весом на ForceBench пользы датчика не показал.
- **Слои ткани, страницы, пакеты:** почти пусто, но есть работы 2022 [2207.11196](https://arxiv.org/abs/2207.11196) и 2024 [2411.13952](https://arxiv.org/abs/2411.13952); ткань с касанием трудно моделировать, нужен робот с самого начала.
- **Предсказание касания, перчатки, быстрая поправка:** переполнено.

## Первый шаг для места 1
До всякой идеи измерить проблему: сколько неудач модель не замечает и продолжает как ни в чём не бывало; видно ли это по касанию там, где по камере не видно. Если неудач таких мало или камера видит их не хуже, направление закрыть.

## Какие датчики ставят (2026-12-26)
192 текста из этой карты: 100 принятых статей и 92 препринта. Датчик удалось определить в 171. Разметка: счёт слов, спорные 92 статьи просмотрены по выдержкам. Точность примерно ±5 статей.

| Датчик | Статей | Принятые | Препринты |
|---|---|---|---|
| Камера в геле (GelSight, DIGIT, Xense, Sharpa и похожие) | 96 | 47 | 49 |
| Матрица давления или магнитная, без картинки | 75 | 40 | 35 |
| 6D сила на запястье | 9 | 6 | 3 |

У 11 статей больше одного вида, поэтому сумма больше 171.

**Перекос.** Статьи отбирали по слову «касание», силовые сюда почти не попадали. Проверка без этого отбора: вся программа ICRA 2026, 927 статей про манипуляцию, названия и аннотации. Камера в геле — 24, датчик 6D на запястье — 8–13 (по контексту, вручную). 6D занижен: при обычном управлении по силе датчик в аннотации часто не называют.

**Руки** (109 текстов, где марка нашлась в описании установки): Franka 46, UR 33, xArm 12, Flexiv 8, AgileX 8, Realman 7. У UR5e и Flexiv Rizon 4s датчик 6D встроен, у Franka силу оценивают по моментам в суставах.
