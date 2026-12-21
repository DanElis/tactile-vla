# Журнал прогонов

Новые записи сверху. Формат: дата, что запускали (коммит, конфиг), результат, вывод, что делаем дальше.

---

## 2026-12-21 — ПЕРВЫЙ УСПЕХ эксперта insert_hole: подушки на пальцах, пробирка поднимается и вставляется
smoke_snap (7dbbb8d): `N0VTLA_ATTACH_SNAP=1 N0VTLA_SCENE_QUERY=1 N0VTLA_UIPC_CONTACT=d_hat=0.0002`, seed 0.
- reset укладывается, FPS 4–6 (было 0.04 без snap).
- после захвата и подъёма (move#2) пробирка на z=0.155 вместе с захватом (раньше всегда 0.001), лёгкий наклон (кватернион −0.015/−0.009).
- `Seed 0 success in 111.15 s`, success rate 1/1, Traceback 0.
Итог цепочки: (1) gsmini-гели без `tet_att_indices` → крепления ищутся sweep-запросом PhysX, а `enable_scene_query_support=False` → 0 вершин, подушки падали; (2) с запросами смещения считаются в позе USD (нулевая конфигурация), подушку надо жёстко перенести на палец; (3) d_hat=0.0002 — иначе пробирка зажата барьером в отверстии.
Дальше: эти три флага — обязательные для любых прогонов UniVTAC с gsmini (сбор данных и eval политики). Проверить несколько seed (MAX_SEED=4), потом eval n0_VTLA_insert_hole. Открыто: на каком сенсоре собраны обучающие данные модели (если GF225/XenseWS — переключить `tactile_sensor_type`).

## 2026-12-21 — с scene queries крепления есть (83/169 вершин), но reset не укладывается в 120 с
smoke_sq (db6f0a6, `N0VTLA_SCENE_QUERY=1`): compute_attachment_data → 83 вершины на каждую подушку; aim на пальцах в позе после reset (L x 0.476–0.497, y −0.028, z 0.168–0.194; R y +0.028). Но FPS 0.04 (~25 с/шаг), `Timeout: reset exceed time limit of 120.0 s` на 4-м шаге.
Причина (по исходникам TacEx/UniVTAC, runs/src/): смещения считаются от позы корпуса в USD — робот в нулевой конфигурации (корпус ~(0.11, −0.02, 0.81)); подушки там же. Reset ставит руку в стартовую позу задачи, и SoftPositionConstraint (strength 1e4) тянет подушки на ~0.75 м — uipc Newton еле сходится.
Почему в оригинале: у GF225 и XenseWS в USD гелей есть предвычисленные `tet_att_indices` (compute_attachment_data_from_given_ids, без scene queries); у GelSight Mini (`tactile_sensor_type='gsmini'` по умолчанию, наш случай) их нет → путь через sweep, а `enable_scene_query_support=False` → 0 вершин, подушки падают. Т.е. в UniVTAC gsmini-вариант, похоже, сломан так же; на каком сенсоре обучали n0_VTLA_insert_hole — выяснить (данные modelscope / статья).
`VisualTactileSensor._reset_idx` в tactile.py подушки не переносит (`write_vertex_positions_to_sim(init_vertex_pos)` закомментирован).
Сделано: `N0VTLA_ATTACH_SNAP=1` — при первом расчёте aim подушка целиком жёстко переносится на aim (Kabsch по привязанным вершинам, `write_vertex_positions_to_sim`), и повторно при скачке aim > `N0VTLA_ATTACH_SNAP_DIST` (0.01 м).

## 2026-12-21 — геометрия подушек в USD верная; sweep не находит корпус даже на 50 мм → scene queries выключены
smoke_attach (4228753). В USD подушки целиком внутри bbox своих корпусов (`gelsight_mini_case_*/case/mesh`, `plate/mesh`; gel→bbox dist 0, inside=169/169), корпуса сведены и обращены друг к другу — так и задумано. Прошлое «4–5 см» — устаревшая поза из articulation data до первого шага, не геометрия.
Перебор радиуса compute_attachment_data: 1/2/5/10/20/50 мм → 0 вершин у обеих подушек. Подушка внутри корпуса, а запрос не находит ничего — запрос к сцене PhysX не работает. В TaskCfg `sim.enable_scene_query_support=False`: при этом PhysX scene queries (sweep_sphere_closest) пустые.
Сделано: `N0VTLA_SCENE_QUERY=1` → `SimulationCfg.enable_scene_query_support=True` (патч SimulationContext.__init__).
Проверка: radius sweep должен дать >0 уже на 0.5–1 мм, aim (n,3), подушки остаются на пальцах в 3D-записи, пробирка поднимается.

## 2026-12-21 — подтверждено: крепления подушек пустые (0 вершин), подушки создаются не на пальцах
smoke_attach (9f60c8d). `compute_attachment_data` — staticmethod `(prim_path_regex '/World/envs/env_.*/Robot/.*gelsight_mini_case_left', verts (169,3), tets (424,4), radius 0.0005)` → 0 точек для обеих подушек; aim всё время (0,3). Т.е. SoftPositionConstraint ни на одну вершину нет — подушки падают.
Позиции при инициализации (мир): подушка L x 0.084–0.100, y −0.013…0.004, z 0.795–0.820; R x 0.075–0.092, y −0.004…0.013, z 0.795–0.821 — **подушки почти совпадают друг с другом**. Корпуса: L (0.121, −0.043, 0.818), R (0.087, 0.010, 0.815) — 6 см друг от друга, 4–5 см от центров подушек. Подушки не на пальцах ещё до первого шага.
Версии: (а) пальцы/рука в этот момент ещё не в той конфигурации, под которую в USD поставлены подушки (или наоборот); (б) подушки берут позу из USD без учёта позы руки; (в) коллизия корпуса не та, что ожидает sweep.
Сделано: при первом вызове compute_attachment_data — bbox вершин, bbox корпуса из USD (+ дочерние меши/коллизии, расстояние гель→bbox), bbox прим гелей в USD, перебор радиуса 1–50 мм (сколько вершин нашлось). `N0VTLA_ATTACH_RADIUS=<м>` — подменить радиус (эксперимент).

## 2026-12-21 — 3D-запись: гелевые подушки не на пальцах, они падают на стол
Запись `N0VTLA_REC=2` (adb98f8, d_hat=0.2 мм; runs/trace/s0_uipc.html, s0_rec.mp4). В uipc 5 тел: slot 1049 вершин, prism_base 1005, prism 1371, gelpad_left 169, gelpad_right 169.
**gelpad_left/right в первом кадре на x≈0.08–0.10, z≈0.79–0.82 и свободно падают: к шагу 58 лежат на столе (z≈0.001–0.005), в ~0.3 м от пробирки, и больше не двигаются.** Захват (z 0.17→0.10→0.25→0.36) и пальцы ходят без них. Физического контакта захват–пробирка в uipc нет вообще: пальцы — PhysX, пробирка — только uipc, подушки — единственная связь, а они не прикреплены.
Это объясняет всё предыдущее: «подушки скользят по пробирке» — неверная интерпретация. Тактильная глубина (27.4 мм) рендерится камерой сенсора по видимой геометрии (пробирка в USD), а не по контакту геля; на подъёме пальцы уходят, пробирка выходит из кадра. Пробирка «не поднимается» — её никто не тянул. Пробирка в отверстии при d_hat=0.2 мм свободна (дно z=0.0015, смещение <0.5 мм).
Механизм крепления (TacEx `sim/uipc_attachments.py`, `UipcIsaacAttachments`): при конструировании для каждой тет-вершины подушки `sweep_sphere_closest` радиусом `attachment_points_radius`=0.5 мм по коллизии пальца; найденные вершины каждый шаг тянет `SoftPositionConstraint` (strength 100) к позициям из позы пальца. Если вершин 0 — молча ничего (animate сразу выходит). Подозрение: при создании подушка не в пределах 0.5 мм от коллизии пальца, либо крепление не создаётся вовсе.
Сделано (d00d9ee): лог `attach init` (cfg, число привязанных вершин, атрибуты) и `attach animate` (размер и среднее aim_positions на 1, 2, 10, 100-м вызове).
Результат (smoke_attach): у класса нет `animate_tet`; методы `_initialize_impl`, `compute_attachment_data(_from_given_ids)`, `_create_animation`, `_compute_aim_positions`. Два крепления: body_name `gelsight_mini_case_left/right`, radius 0.5 мм, strength_ratio 1e4, rigid object — Articulation. В `__init__` n_points=0, но `_is_initialized=False` — данные считаются позже, так что это ещё не диагноз.
Сделано: логи после `_initialize_impl` (n_points, offsets, bbox привязанных точек и позиций вершин подушки, поза тела пальца), аргументы/результат `compute_attachment_data`, `_create_animation`, bbox aim на 1, 2, 10, каждом 100-м вызове.
Инцидент: на локальной машине кончилось место на C: (Docker vhdx 72 ГБ), журнал при записи обнулился и был запушен пустым в d00d9ee; восстановлен из 1b100ee.

## 2026-12-14 — визуализация: видео по шагам и 3D-запись uipc
Чтобы видеть, что происходит, а не гадать по числам: `N0VTLA_REC=<k>` (вместе с `N0VTLA_TRACE`) пишет каждые k шагов первых `N0VTLA_REC_MOVES` (4) движений:
- `runs/trace/s<seed>_rec.mp4` — головная и наручная камеры + тактиль обоих пальцев (rgb_marker, depth), сверху шаг, z захвата, поза пробирки, пальцы, min_depth;
- `runs/trace/s<seed>_uipc.html` — самодостаточный 3D-просмотрщик (three.js с CDN): поверхности всех uipc-тел по кадрам, ползунок времени, видимость/прозрачность тел, каркас, разрез плоскостью x/y/z (видно пробирку внутри подставки), график z захвата/пробирки. Сырые данные — `s<seed>_uipc.npz` (int16, точность ~мкм), пересобрать: `python scripts/uipc_viewer.py <npz> [--stride 2]`.
Файлы перезаписываются после каждого записанного move, так что падение/таймаут не теряют запись. Просмотрщик проверен локально на синтетике; на реальном uipc — ещё нет (разметка тел по `_surf_vertex_offsets`, при ошибке — одна строка `rec 3d labels error` и всё одним телом).

## 2026-12-14 — d_hat=0.2 мм: пробирка проходит в отверстие, но захват её всё равно не поднимает
smoke_dhat (8ed665c, `N0VTLA_UIPC_CONTACT=d_hat=0.0002`):
- подъём на 15 см: свободное падение до самого низа, z=0.001 к 24-му шагу (раньше застревала на 0.039). Отверстие больше не держит.
- штатный эпизод: пробирка за 4 шага опускается со спавна 0.0043 на 0.001 и чуть наклоняется (кватернион до 0.004/−0.005). Захват опускается до z=0.100, пальцы 0.0059, контакт 27.5 мм; на подъёме (move#2) z захвата 0.102→0.166, пробирка ровно на 0.001, контакт теряется к шагу 188. Опять скольжение. Финал: cuRobo не может спланировать к x=0.78.
Странность: z=0.001 — это уровень стола (сбоку от подставки она тоже ложится на 0.001), а bbox подставки начинается с 0.0013 и в нижнем срезе отверстия есть вершина на оси (дно?). Т.е. пробирка либо в сквозном отверстии стоит на столе, либо провалилась сквозь дно подставки — тогда она пересекается с ним и может быть заперта.
При массе ~0.4 г (плотность 10, ⌀20×130 мм) для подъёма нужно ~4 мН, трение μ=0.5 при видимом вдавливании геля должно справляться. Остаётся: пробирка заперта снизу или трение гель–пробирка фактически не работает.
Проверка (все с d_hat=0.0002): (A) g=+9.8 — свободная пробирка всплывёт; (B) трение 3; (C) плотность 1000.

## 2026-12-14 — зазор пробирка/отверстие = d_hat: пробирка всё время в зоне барьера
smoke_geom (cd35fc3, `N0VTLA_GEOM=1`), поверхности uipc в мировых координатах:
- prism: r_max 10.00 мм от z=10 мм выше дна, снизу скругление (0–5 мм: 3.2, 5–10: 8.3), высота 130 мм, начало позы = дно (z 0.0043).
- prism_base: отверстие r_min 10.50 мм по всей глубине (верх на z=51 мм), снизу скругление.
- wildmeshing 2.0.0, но строк `meshgen` нет при подключённом патче `MeshGenerator` → скорее всего тетра-сетки готовые из USD (r ровно 10.00/10.50 — не похоже на огрублённую сетку). Гипотеза про wildmeshing ослабла.
Радиальный зазор 0.5 мм = `d_hat` 0.0005. У многоугольника грани ближе вершин (на cos(π/n)), так что реальные расстояния пробирка–стенка < d_hat по всему периметру → барьер IPC давит со всех сторон → огромная N и трение μN, захват μ=0.5 не перетягивает; при μ=0 — медленное сползание по барьеру. В (B) падающая пробирка застряла, когда в отверстие на ~2 мм вошла часть полного радиуса (дно на 39 мм, верх отверстия 51 мм, скругление 10 мм) — сходится.
Сделано: `N0VTLA_UIPC_CONTACT="d_hat=0.0002,..."` (любые поля `cfg.contact`).
Проверка: d_hat=0.0002 — (1) подъём на 15 см: должна упасть до гнезда 0.004; (2) штатный эпизод — поднимается ли пробирка захватом, успех.

## 2026-12-14 — динамика uipc в порядке; пробирка застревает в отверстии подставки (геометрия)
smoke_uipc_exp4 (d90b536):
- (C) сдвиг на 10 см по y, z+3 см: свободное падение 0.035→0.001 за 10 шагов (по формуле ~10), лежит на столе. **ABD интегрируется нормально.**
- (B) подъём на 15 см: свободное падение до z=0.039 к 18-му шагу (11.6 см за 0.15 с, по формуле 0.11 м), дальше резкая остановка и ползёт 0.039→0.038. Штатное положение — 0.004, т.е. пробирка застревает на 3.5 см выше своего гнезда.
- (A) трение 0, z+3 см: ползёт 0.035→0.029 за 128 шагов. Без трения всё равно не падает, значит, держит не трение, а барьер: отверстие уже пробирки (натяг), пробирка зажата нормальной силой.
Вывод: проблема в коллизионных сетках uipc. TacEx (`uipc_object.py`), если в USD нет `tet_indices`, строит тетра-сетку каждого uipc-объекта, включая ABD, через wildmeshing (`TetMeshCfg(stop_quality=8, max_its=100, edge_length_r=1/5, epsilon_r=0.001)`, coarsen=True). У нас wildmeshing 2.0.0 вместо >=0.4.1 → другая сетка (огрубление/огибающая), отверстие могло сузиться. Похоже на issue #18 у других.
Сделано: `N0VTLA_GEOM=1` — bbox всех актёров и радиальный профиль (r_max пробирки, r_min отверстия по 5-мм срезам z) по поверхностям uipc; лог каждой тетраэдризации (`meshgen`: вход → выход, bbox) и версии wildmeshing.

## 2026-12-14 — без SoftTransformConstraint пробирка всё так же висит: дело не в ограничении
smoke_uipc_exp3 (c889483), пробирка поднята на 3 см, плотность 10, g=−9.8. `N0VTLA_NO_SOFTCONSTRAINT=prism` (оверрайд применился) и `N0VTLA_CONSTRAINT_RATIO=prism:0.01` — одинаково: z=0.034 с 4-го по 128-й шаг, захват сжимается (27.4 мм), на подъёме контакт теряется на z≈0.148, пробирка на месте. Финал тот же: cuRobo не может спланировать к x=0.78.
Новая гипотеза — **заклинивание в подставке трением**. Регуляризованное трение IPC при |v| < eps_velocity (0.1 м/с, а у нас скорости ~мм/с) — вязкое: F = μ·N·v/eps_v, откуда v = m·g·eps_v/(μ·N). Если N задаёт геометрия (стенки отверстия prism_base в пределах d_hat=0.5 мм или с натягом), а не вес, то v ∝ m·g с коэффициентом, не зависящим от массы, — ровно то, что видно в exp/exp2. Поднятая на 3 см пробирка, вероятно, всё ещё внутри отверстия. Тогда и захват (μ=0.5, подушки) не перетягивает трение о стенки. Причина натяга у нас и не у авторов — возможно, `wildmeshing` 2.0.0 вместо >=0.4.1 (другая сетка).
Сделано: `N0VTLA_SHIFT_OBJ=prism:dx/dy/dz` (заспавнить в стороне от подставки).
Проверка: (A) трение 0 — пробирка должна упасть за ~9 шагов; (B) подъём на 15 см — над подставкой, свободное падение; (C) сдвиг на 10 см по y — рядом с подставкой.

## 2026-12-14 — плотность 1000: падает, но вязко; скорость ∝ m·g
smoke_uipc_exp2 (d23aa16), пробирка поднята на 3 см. Плотность 1000: опускается за ~128 шагов (~1 с) вместо ~10 шагов свободного падения, ~0.2–0.5 мм/шаг, ложится на z=0.002; захват на подъёме по-прежнему соскальзывает. `tol_rate=1e-6` ничего не меняет (ни при 10, ни при 1000). Сводка: при плотности 10 и g=−200 — 0.07 мм/шаг, при 1000 и g=−9.8 — ~0.4 мм/шаг, т.е. скорость ∝ m·g → вязкое сопротивление с коэффициентом, не зависящим от массы (пружина к позиции прошлого шага). Подозрение — `SoftTransformConstraint` (strength_ratio 100), который UniVTAC вешает на каждое тело: даже при `is_constrained=0` он, видимо, действует.
Сделано: `N0VTLA_NO_SOFTCONSTRAINT=prism` (не навешивать ограничение), `N0VTLA_CONSTRAINT_RATIO=prism:<k>`.

## 2026-12-14 — при g=−200 пробирка ползёт с постоянной скоростью; допуски Ньютона ни при чём
smoke_uipc_exp (cb17566), пробирка поднята на 3 см: `world.is_valid=True`, предупреждений uipc нет. g=−9.8 — стоит на 0.034. g=−200 — опускается линейно ~0.07 мм/шаг (0.035→0.023 за 128 шагов), без ускорения, как в сверхвязкой среде. `velocity_tol=transrate_tol=0.001` при g=−9.8 — стоит. Значит, Newton «сходится» на почти нулевом шаге.
Гипотеза: плохая обусловленность у лёгкого ABD — плотность пробирки 10 кг/м³, инерция m/dt² в ~10³ раз меньше `m_kappa`=100 МПа, а PCG останавливается на относительной точности `tol_rate`=1e-3 и недорешивает поступательную часть. Проверка: `N0VTLA_OBJ_DENSITY=prism:1000`, `N0VTLA_UIPC_LINSYS=tol_rate=1e-6`.

## 2026-12-14 — пробирка не падает под гравитацией: ABD в uipc фактически стоит
smoke_lift (`N0VTLA_LIFT_OBJ=prism:0.03`): пробирка заспавнена на z=0.035 и висит на 0.034 все 283 шага, в воздухе; захват честно хватает её на этой высоте (контакт 27.4 мм), подъём — снова скольжение, пробирка на месте. smoke_friction (`N0VTLA_UIPC_FRICTION=3`, применилось): без изменений. Значит, дело не в трении: affine body в uipc не интегрируется под гравитацией/контактом. При этом тела двигаются через ограничение (`set_pose` гнезда с поворотом π отработал). Поза читается из `SceneIO.simplicial_surface` после `world.retrieve()` — это мировые координаты uipc, не устаревший USD.
Гипотеза: критерий сходимости Ньютона (`velocity_tol` 0.05 / `transrate_tol` 0.1, dt=1/120) — если первый шаг считается «сошедшимся», смещение не применяется и скорость не копится. Альтернативы: ошибка world/sanity check, ABD-бэкенд на нашей сборке (sm80/CUDA 12.4).
Сделано: `N0VTLA_UIPC_GRAVITY`, `N0VTLA_UIPC_NEWTON`, `N0VTLA_UIPC_LOG`, `N0VTLA_UIPC_NOSANITY`; печать полного uipc cfg и `world.is_valid()` после setup_sim.

## 2026-12-14 — пошагово: подушки скользят по пробирке, пробирка не сдвигается ни на 0.1 мм
smoke_trace5 (3298727): пальцы с 0.02 сходятся с шага ~90, контакт с шага ~104 (min_depth 28.6 → 27.4 мм к шагу 120), пальцы встают на 0.0058. Подъём: захват идёт z 0.103 → 0.126 (2.3 см) при неизменной глубине 27.38/27.55 — гель скользит вдоль цилиндра с тем же вдавливанием; на z≈0.141 контакт пропадает (подушки сошли с верха пробирки). Поза пробирки всё время ровно `[0.400, 0, 0.004]` — ни подъёма, ни сдвига даже на 0.1 мм. Для тела плотностью 10 кг/м³ при трении 0.5 и заметной нормальной силе так быть не должно → либо трение uipc фактически не работает, либо пробирка заклинена в подставке (или вообще не динамична).
Сделано (эксперименты через pystack_run, без правки UniVTAC): `N0VTLA_LIFT_OBJ=prism:0.03` — заспавнить пробирку на 3 см выше (упадёт ли под гравитацией); `N0VTLA_UIPC_FRICTION=<k>` — коэффициент трения uipc по умолчанию.

## 2026-12-10 — пробирка не пришпилена: `is_constrained=0` у всех объектов
db06947/f9c2e0d: prism, prism_base, slot — animator-колбэк вызывается каждый шаг, статус `unset`, `is_constrained=[0]`. Гипотеза об ограничении отпала: пробирка свободна и выскальзывает из захвата. Параметры контакта uipc стандартные (трение вкл., friction ratio 0.5, d_hat 0.0005, eps_velocity 0.1 в UniVTAC), libuipc вендорен в репозитории UniVTAC — тот же код, что у авторов. Отличия нашей среды: A100/sm80 + CUDA 12.4, `wildmeshing` 2.0.0 (тетраэдризация гелевых подушек FEM; tacex_uipc требует >=0.4.1).
Сделано: пошаговая трассировка во время захвата и подъёма (`tstep`: z захвата, поза пробирки, пальцы, мин. тактильная глубина каждые 4 шага).

## 2026-12-10 — тактиль работает; пробирка выскальзывает (или пришпилена)
4b10a9c (runs/trace, smoke_trace3.log): тактильная глубина корректна — после захвата min_depth 27.4/27.5 мм при far plane 34 мм, на depth-картинке ровная полоса отпечатка цилиндра, ~2000 разных значений; rgb/rgb_marker рендерятся. После подъёма (m02) и дальше — 34.0 везде, т.е. подушки ушли вверх без пробирки. Рендер тактиля на A100 не виноват.
Тот же симптом у других: UniVTAC issue #18 «Success rate extremely low in data collection» (lift_bottle / put_bottle_in_shelf, ~2000 эпизодов, все провалы), не решён — мейнтейнер просит видео. Issue #16 (шумный рендер) решён повышением качества рендера — это про камеры, не про физику.
Гипотеза: объекты uipc в UniVTAC удерживаются мягким ограничением позы (`SoftTransformConstraint`, `is_constrained`, animator-колбэк `Actor._set_pose_animate`); после сброса `remove_animate()` должно его снимать. Если на нашей сборке libuipc снятие не происходит (или атрибут по умолчанию 1), пробирка пришпилена к начальной позе — ровно наблюдаемое. Альтернатива — мало трения/усилия.
Сделано: трассировка печатает для каждого актёра число вызовов animator-колбэка, последний статус (set/unset) и фактический `is_constrained`.

## 2026-12-10 — uipc шагает, пальцы сжаты, пробирка остаётся в подставке
10a02cf (runs/trace, runs/smoke_trace2.log): `uipc_frame = uipc_steps = step` (129 → 190 → 287) — колбэк uipc вызывается на каждом шаге физики, гипотеза (а) отпала. Пальцы после захвата 0.0058/0.0058 (из 0.04) и так до конца. На кадрах головной камеры: m01 — захват на пробирке в чёрной подставке; m03 — рука над гнездом пустая, зелёная пробирка стоит в подставке. Т.е. захват сомкнулся, но не держит.
Захват в UniVTAC адаптивный (`use_adaptive_grasp=True`, `adaptive_set_gripper`): пальцы сходятся, пока мин. глубина тактильного сенсора равна far plane (нет контакта); при контакте шаг уменьшается, стоп — когда глубина < порога. Если тактильная глубина на A100 рендерится неверно, захват остановится без усилия (или сожмётся мимо гелевых подушек). Отдельные подозрения: подушки uipc не следуют за пальцами; мало трения в uipc.
Сделано: трассировка печатает `get_min_depth()`, far plane и статистику depth обоих сенсоров, сохраняет их depth/rgb/rgb_marker в PNG.

## 2026-12-08 — трассировка: **пробирка не двигается** (prism стоит на месте весь эпизод)
5dcb9c9, seeds 0–1: grasp (захват опустился до z=0.103 над пробиркой), подъём до z=0.256, перенос к гнезду (x≈0.59–0.62, z≈0.365) — все планы ok. Но prism всё время `[0.400, 0.000, 0.004, 1,0,0,0]` — пробирка не поднялась. Поэтому поза «пробирки в руке» = (захват − пробирка) ≈ (+0.19, …, +0.36), и цель финального опускания уезжает на x≈0.78–0.84, z≈0.59. cuRobo отвечает `MotionGenStatus.INVALID_PARTIAL_POSE_COST_METRIC`: при ограничении [1,1,1,1,1,0] (x, y и ориентация фиксированы) старт x=0.59 и цель x=0.78 несовместимы. То есть cuRobo ни при чём — следствие того, что захват не держит пробирку.
Пробирка и гелевые подушки — объекты uipc; uipc продвигается колбэком физики (`UipcSim.setup_sim` → `SimulationContext.add_physics_callback("uicp_step", self.step)`). Гипотезы: (а) колбэк не вызывается (uipc стоит), (б) пальцы не сжимаются, (в) контакт/трение uipc не держит.
PNG трассировки ушли в `external/UniVTAC/runs/trace` (процесс работает из UniVTAC) — smoke теперь делает путь абсолютным. В трассировку добавлены `uipc_frame`, счётчик вызовов `UipcSim.step` и положения пальцев.

## 2026-12-08 — эксперт: cuRobo не планирует финальное опускание в отверстие
Во всех 5 сидах: `Arm motion planning failed on action 0: move(Pose(p≈(0.78–0.84, ±0.05, 0.59), q≈(0,1,0,0.006)))`, `pre_dis 0.008`, `constraint_pose [1,1,1,1,1,0]` — это 4-й move в `insert_hole.pre_move` (второй place_actor: pre_dis 0.01 − dis 0.002, с ограничением). Захват, подъём и первый подход прошли. Подозрительна сама цель: гнездо стоит на x≈0.6±0.02, отверстие на z≈0.1, а цель захвата — x≈0.8, z≈0.59, т.е. на ~0.2 м дальше и ~0.3 м выше ожидаемого. Цель строится из позы пробирки в руке → вероятно, пробирка в захвате провернулась/выскользнула (контакт гелевых подушек через uipc) или её поза читается неверно.
Строки прогресса UniVTAC пишутся через `\r` — grep по логу без `tr '\r' '\n'` их склеивает.
Сделано: `N0VTLA_TRACE=<dir>` в pystack_run.py — после каждого `BaseTask.move` печатает позы захвата и всех актёров и сохраняет PNG головной камеры; каждый вызов cuRobo печатает success/status/цель/ограничения/начальные суставы. smoke режет лог по `\r`.

## 2026-12-08 — **HEADLESS=1: зависание ушло**, эксперт 0/5 (Plan False)
0cfd42b: experience `isaaclab.python.headless.rendering.kit`, scene creation 1.1 с, simulation start 25.6 с, дальше эпизоды идут: seeds 0–4 по ~47–52 с, все `Plan False, Check False`, итог 0/5, в логе прогресса только «Step 6», видео по 4 КБ (почти пустые). Тактиль работает: снимок стека — в `gpu_taxim ... __compute_gel_pad_deformation` из `insert_hole.pre_move → move → take_dense_action → _step → _update_render`. uipc пишет дампы в `data/insert_hole/demo/scene/dump`. Процесс сам вышел с кодом 0 за 323 с.
`Plan False` в UniVTAC ставят: провал cuRobo (`Arm/Gripper motion planning failed on action N` через logging.error), `keep_contact` (плоская depth тактиля) или `max_save_frames`. Причину ищем в логе — smoke теперь выводит строки `planning failed`.

## 2026-12-08 — **причина зависания: GUI-режим Kit без дисплея (omni.usdphysicsui)**
py-spy + /proc/pid/maps (8817e2e): 1667 из 1670 сэмплов — MainThread, стек: play() → `_app` (kit app update) → `omni.kit.loop-isaac` → `carb.events` → `omni.timeline` (событие Play) → `omni.usd` → `omni.stageupdate` → **`libomni.usdphysicsui.plugin.so`** (листовой кадр в libc). Т.е. на Play бесконечно крутится C++-плагин UI физики. Его Python-часть (`omni.physx.ui`) при старте падает (`Failed to startup python extension`), окна нет (`Failed to acquire IWindowing`, в профиле `_wait_for_viewport`).
Почему: `collect_data.py` включает livestream (а с ним headless) только при `render_frequency: 0`; в demo.yml — 1, и `headless` не задан → AppLauncher грузит полный GUI-experience. В hang_bisect стоял `headless=True` — поэтому минимальные сцены не висли. `eval_policy.py` ставит livestream=2 → headless, его это не касается.
Исправлено: `export HEADLESS=1` в `scripts/univtac_env.sh` (AppLauncher Isaac Lab 2.1.1 читает переменную `HEADLESS`, если `--headless` не передан). smoke печатает строку `Loading experience file`.

## 2026-12-08 — py-spy: главный поток крутится в нативном коде, адреса без символов
ptrace_scope=1, py-spy 0.4.4 запустил процесс дочерним и записал 1654 сэмпла за 6 мин: 1608 — MainThread (остальные потоки почти не работают). Два самых частых стека главного потока (756 и 730 сэмплов) — одна и та же цепочка из ~14 нативных кадров, листовой кадр, судя по адресу, в libc (тот же диапазон, что pthread_cond_timedwait у других потоков) → похоже на цикл ожидания с опросом (yield/sleep), а не на долгий расчёт. Кадр 0x7f9087c1e4ea/…e895 встречается в цепочке дважды — вложенный вызов через один и тот же диспетчер (вероятно, событие/колбэк Kit). Имена библиотек py-spy не показал: плагины Kit грузятся через dlopen.
Сделано: smoke в режиме PYSPY каждые 5 с сохраняет `/proc/<pid>/maps` дочернего процесса (`runs/smoke_maps_<task>.txt`), `pyspy_summary.py` по ним переводит адреса в `lib.so!символ+смещение` (nm / nm -D из binutils).

## 2026-12-08 — физика на CPU (переопределение сработало) — висит там же
4414a6f: `SimulationContext patched`, `override SimulationCfg: device=cpu enable_ccd=True`. Порядок в логе Kit тот же, последняя строка — опять `[omni.physx.plugin] Using CUDA device ordinal 0.` (PhysX поднимает CUDA даже при CPU-симуляции), дальше главный поток крутится в play() 10 мин. Вывод: GPU-конвейер PhysX не причина.
gdb на сервере нет. Сделано: smoke `PYSPY=1` — py-spy сам запускает процесс дочерним и пишет профиль с C++-кадрами (`--native --threads`), `scripts/pyspy_summary.py` печатает самые частые стеки самых занятых потоков; печатается `ptrace_scope` (при 2–3 py-spy и дочерний процесс трассировать не сможет).

## 2026-12-07 — переопределение на CPU не применилось; что видно в логе Kit
smoke с `N0VTLA_SIM_DEVICE=cpu`: «SimulationContext через хук не создавался» — meta_path-хук под Kit не срабатывает, физика по-прежнему на GPU. Значит, прошлый «CPU»-прогон на самом деле тоже был на GPU.
Порядок в логе Kit внутри play() (колбэки инициализации ассетов Isaac Lab на PLAY): контекст тензоров PhysX (device 0) → Articulation Robot (15 тел, 9 сочленений) → ground_plate → uipc-тела slot, prism_base, prism, gelpad_left → render product `Replicator` (rgb + distance_to_image_plane) → gelpad_right → `Replicator_01` (rgb + depth) → `[omni.physx.plugin] Using CUDA device ordinal 0.` → тишина. Две камеры с глубиной появляются сразу после гелевых подушек — это, видимо, камеры сенсоров GelSight Mini; головной и запястной камер в логе ещё нет.
Сделано: хук переопределений переписан на `sys.addaudithook` (патчит класс при первом же событии после загрузки модуля, не зависит от загрузчиков Kit); smoke: `GDB=1` — процесс запускается под gdb (ребёнка трассировать можно), через TIMEOUT_MIN — SIGINT и нативный стек главного потока.

## 2026-12-07 — бисекция: минимальные сцены не виснут; задача с физикой на CPU — висит
hang_bisect (e792fd0): все 6 вариантов VERDICT OK — cpu/cuda, CCD, камера rgb и rgb+depth; `sim.reset()` 0–4 с. Каждый процесс после VERDICT висел до таймаута 5 мин — зависает `app.close()` (на результат не влияет, но иметь в виду: collect/eval могут не выходить сами).
Значит, A100 + GPU PhysX + CCD + RTX-камера с глубиной сами по себе работают. Виновато то, чего нет в минимальной сцене: робот с гелевыми подушками, сенсоры GelSight Mini (TacEx), объекты uipc.
smoke с `N0VTLA_SIM_DEVICE=cpu`, 20 мин: снова главный поток в play() ← reset() ← direct_uipc_rl_env.py:133; scene creation 1.3 с. Строки `[N0VTLA] override` в выжимке нет — не ясно, применилось ли переопределение (у TacEx `if SimulationContext.instance() is None:` перед созданием).
Сделано: smoke печатает, сработал ли хук, и хвост лога Kit при ненулевом коде. Следующий прогон — CPU + подробный лог Kit (`N0VTLA_CARB="/log/level=verbose;/log/fileLogLevel=verbose"`), чтобы увидеть, на каком C++-шаге play() стоит.

## 2026-12-05 — зависание в SimulationContext.play() при sim.reset()
С pystack: 8 снимков из 8 — главный поток в `isaacsim.core.api SimulationContext.play()` (simulation_context.py:864) ← `sim.reset()` ← `DirectUipcRLEnv.__init__` (direct_uipc_rl_env.py:133). Верхний кадр — play(), т.е. висим в C++, а не в Python-колбэке. Лог Kit обрывается на 44.5 с: пути мешей gelpad → PhysX «Using CUDA device ordinal 0» → `[MBVH] raytracingMotion/enable: ON` → Replicator attach `distance_to_image_plane` и `rgb` → ещё одно «Using CUDA device ordinal 0». `~/.cache/ov` не растёт (36K): дело не в сети и не в кэше. livestream в этом прогоне выключен (`render_frequency: 1` в demo.yml).
Подозреваемые: (1) GPU PhysX (UniVTAC: `PhysxCfg(enable_ccd=True)`, device по умолчанию cuda; в коде есть закомментированный `device="cpu"`); (2) первый RTX-кадр с depth-аннотатором / motion BVH на GPU без RT-ядер (rtx_check рендерил только rgb и без GPU-физики); (3) TacEx/uipc.
Сделано: `scripts/hang_bisect.sh` — минимальные сцены Isaac Lab (куб + пол) в 6 вариантах: cpu/cuda × CCD × камера none/rgb/rgb+depth, у каждого свой timeout. `pystack_run.py` теперь умеет переопределять SimulationCfg настоящей задачи без правки UniVTAC: `N0VTLA_SIM_DEVICE=cpu`, `N0VTLA_NO_CCD=1`, `N0VTLA_CARB="/k=v;..."`.

## 2026-12-05 — smoke после LFS: висит > 1 ч, главный поток 100% CPU
LFS: 114 указателей заменены файлами (226 МБ), осталось 0. Затем smoke_univtac: в логе последняя строка Kit на 6.6 с (RTX/iray init), дальше тишина > 80 мин; GPU 0 %, 18.6 ГБ; python: главный поток R 100 % CPU, 258 потоков; `timeout 60m` прислал SIGTERM — Kit его проигнорировал. py-spy не подключается (ptrace запрещён, без sudo никак); с PyPI uv в интерактивной оболочке снова connect timeout (без UV_HTTP_* из скриптов).
Неясно, зависание это или работа: stdout перенаправлен в файл → print() UniVTAC буферизовался, в логе видны только строки Kit.
Сделано: `scripts/pystack_run.py` — запуск через faulthandler, стеки всех потоков в файл каждые 120 с (без ptrace) и по `kill -USR1`; smoke теперь с PYTHONUNBUFFERED=1, `timeout -k 120`, печатает последний снимок стеков.

## 2026-12-05 — модель готова (GATE_C PASS); smoke UniVTAC: ассеты TacEx — указатели LFS
**install_n0vtla_uv.sh** прошёл целиком с первого раза: torch 2.7.1+cu126 (cuda available, A100), jax 0.5.3 видит GPU, transformers 4.53.2 пропатчен (5 файлов), dinov2-base в кэше, чекпойнт n0_VTLA_insert_hole 7.7 ГБ + `assets/n0_insert_hole_norm/norm_stats.json`. gate_c_check: pi05=True, action_dim 32, horizon 50, gemma_2b + gemma_300m, bf16; (A)–(D) PASS.
**smoke_univtac.sh**: Kit стартовал (ошибки IWindowing/drop_support/get_keyboard — норма для headless), но `Could not open asset @.../GelSight_Mini/Gripper/uipc_gelpads_high_res_wrist.usd@` → `Could not find prim /World/envs/env_.*/Robot/gelpad_left`, эпизод не начался. Причина: все USD в tacex_assets — 130-байтовые указатели git LFS. В UniVTAC нет `.gitattributes`, поэтому `git lfs pull` их не видит; на GitHub объекты есть (media.githubusercontent.com отдаёт файл, sha256 совпадает). Указателей ~140 в third_party/TacEx (+46 в policy/smolvla, не нужны).
Сделано: `scripts/fetch_lfs_pointers.sh` (ищет указатели по содержимому, качает curl-ом, проверяет sha256), шаг `lfs` в install_univtac_uv.sh, предупреждение об указателях в smoke_univtac.sh.

## 2026-11-29 — **UniVTAC установлен через uv** (install_univtac_uv.sh)
После overlay-порта tinygltf и повторов uv: libuipc + tacex_uipc собраны за 1182 с. verify: isaacsim 4.5.0.0, isaaclab 0.41.3, nvidia-curobo 0.7.7, tacex 0.1.0, torch 2.5.1+cu124, torchvision 0.20.1+cu124, torch-scatter 2.1.2 (из sdist), numpy 1.26.4, warp-lang 1.0.0, opencv 4.11; импорты torch/curobo/uipc/torch_scatter/cv2/zmq/msgpack ок, curobo видит cuda:0.
Был один сетевой сбой: connect timeout к pypi.org (10 с × 3) — подняли UV_HTTP_CONNECT_TIMEOUT=60, UV_HTTP_RETRIES=10.
Замечание: `wildmeshing` встал 2.0.0 (tacex_uipc требует только >=0.4.1) — если в UniVTAC всплывёт ошибка в wildmeshing, закрепить 0.4.x.
Ассеты UniVTAC лежат в самом репозитории (`assets/`), докачивать не нужно. `eval_policy.py` и `collect_data.py` принудительно ставят `livestream=2` (WebRTC) и `enable_cameras`.
Следующий шаг: `scripts/smoke_univtac.sh` — эксперт собирает 1 эпизод insert_hole, печатает структуру HDF5; параллельно — статус `install_n0vtla_uv.sh`.

## 2026-11-29 — uipc: vcpkg собрал 34/39 портов, упал на хэше tinygltf
tacex встал (torch_scatter собран из sdist). В uipc vcpkg собрал catch2, boost, spdlog, tbb и др., затем `tinygltf 2.9.3`: `download from https://github.com/syoyo/tinygltf/archive/v2.9.3.tar.gz had an unexpected hash`. Тот же архив, скачанный с другой машины без прокси, даёт тот же «фактический» SHA512 (6dbcff3e…) → архив тега на GitHub изменился, прокси ни при чём. Ошибки `CMAKE_MAKE_PROGRAM is not set` / `CMAKE_C_COMPILER not set` ниже — следствие оборванного configure.
Исправлено: `VCPKG_HASH_FIXES` в install_univtac_uv.sh — копия порта tinygltf 2.9.3 из истории vcpkg (git-tree 79294fe) с новым SHA512 в `external/vcpkg-overlay`, `VCPKG_OVERLAY_PORTS`. tinygltf — header-only, риск минимальный. Полный лог сборки теперь в `runs/uipc_build.log`, при падении печатается выжимка.

## 2026-11-29 — torch_scatter: data.pyg.org через прокси не качается
Сначала 404 (колесо лежит в каталоге `torch-2.5.0+cu124`, не `2.5.1`), после исправления — 16 КБ из 10.2 МБ за 5 мин и обрыв SSL. Индекс pyg (html) открывается, а сами файлы через прокси почти не идут.
Исправлено: колесо пробуется с быстрым отказом (< 20 КБ/с дольше 60 с), иначе torch-scatter 2.1.2 собирается из sdist с PyPI (`FORCE_CUDA=1`, `TORCH_CUDA_ARCH_LIST=8.0`); проверка — `scatter_sum` на CUDA. Колесо можно положить вручную в `external/downloads/`.

## 2026-11-29 — install_univtac_uv.sh: до tacex дошло, упало на torch_scatter
Шаги tools…curobo прошли; cuRobo собран за 277 с (TORCH_CUDA_ARCH_LIST=8.0, системный CUDA 12.4).
Падение в tacex: `tacex/setup.py` требует `torch_scatter @ https://data.pyg.org/whl/torch-2.8.0+cu128/...pt28cu128...whl` — колесо под чужой torch (оригинальный install.sh потом его сносит и ставит pt25cu124). uv не докачал его через прокси: таймаут после 3 попыток.
Исправлено: колесо `torch_scatter-2.1.2+pt25cu124` качается curl-ом (с ретраями и докачкой) в `external/downloads`, зависимость tacex подменяется через `uv --override` на этот файл — pt28-колесо больше не нужно. `UV_HTTP_TIMEOUT=300` в обоих установщиках.
Следующий шаг: `install_univtac_uv.sh tacex uipc extras verify`.

## 2026-11-28 — preflight (a6504ae): всё зелёное
Системный CUDA **12.4** в `/usr/local/cuda-12.4` (шаг cuda возьмёт его симлинком, runfile не нужен). Все адреса — 200 за <1.2 с, включая runfile CUDA, `paligemma_tokenizer.model` и текстуру с S3. Ложных FAILED нет.
Следующий шаг: полная установка `install_univtac_uv.sh` и параллельно `install_n0vtla_uv.sh`.

## 2026-11-28 — install_univtac_uv.sh preflight
- gcc/g++ 11.4, make, git, curl, zip/unzip, pkg-config, git-lfs — всё есть; cmake/ninja нет (их ставит шаг base). **nvcc в системе уже есть** — версия не напечаталась (баг preflight). Диск: 60 ГБ свободно — впритык, runfile CUDA лучше не качать, если есть системный 12.4.
- Сеть идёт через HTTP-прокси (переменные http(s)_proxy заданы): github, PyPI, pypi.nvidia, pytorch, data.pyg.org, huggingface — 200 за <1 с. S3 с ассетами Isaac через curl тоже 200 за 1 с. Значит, 20-минутные таймауты текстур в rtx_smoke — это загрузчик текстур Kit (`gpu.foundation`), который, видимо, не использует http_proxy, а не отсутствие сети. Для UniVTAC это, скорее всего, не важно: сцена грузится из локального `SCENE_ASSETS_ROOT` (`envs/_base_task.py`), Nucleus в коде не упоминается. Если всплывёт — зеркалировать нужные файлы локально.
- 404 на `developer.download.nvidia.com/compute/cuda/` и 403 на `storage.googleapis.com/big_vision/` — это проверка «каталогов» (листинг запрещён), а не сами файлы; preflight переделан на проверку конкретных файлов (runfile CUDA 12.4.1, `paligemma_tokenizer.model`).
- Ложные `FAILED in step: preflight` — ERR-trap срабатывал внутри `$(zip --version | head -1)` при pipefail; исправлено (trap пишет только из основного шелла), печать proxy больше не выводит адрес.
Сделано: шаг cuda берёт системный CUDA 12.4 симлинком (`external/cuda-12.4 -> /usr/local/cuda-12.4`) или любой корень через `USE_SYSTEM_CUDA=...`; preflight печатает список toolkit-ов на машине.
Следующий шаг: повторить preflight (увидеть версию nvcc и результаты по файлам), затем полная установка.

## 2026-11-28 — rtx_smoke.sh: **VERDICT OK, A100 рендерит камеры**
С `univtac_env.sh` (один ICD) + libGLU + requests: SimulationApp стартовал за 100 с (первый запуск, компиляция шейдеров), RTX `RaytracedLighting`, кадр 320×240 с 3-го шага, std=108.7. Значит, симулятор можно запускать на этой A100, RTX-машина не нужна.
**Новая проблема — сеть до S3 с ассетами Isaac.** Три текстуры ground plane (`omniverse-content-production.s3-us-west-2.amazonaws.com/.../Grid/Materials/Textures/*.png`) не прочитались, и на каждую ушло ~20 мин таймаута: весь тест шёл ~1 ч 10 мин вместо пары минут. apt здесь идёт через внутреннее зеркало (`rgm-s-nx01.hq.root.ad`), так что, видимо, прямого выхода в интернет нет. Если UniVTAC тянет что-то из Nucleus/S3, каждый эпизод будет ждать эти таймауты. Проверить: строки `net` в `install_univtac_uv.sh preflight`; если S3 недоступен — искать прокси или локальную копию ассетов (`/persistent/isaac/asset_root/default`) и проверять, какие ассеты UniVTAC берёт не из своего `assets/`.
Сделано: `scripts/install_univtac_uv.sh` (uv-вариант install.sh по шагам: CUDA 12.4 runfile в `external/cuda-12.4`, vcpkg в `external/vcpkg`, Isaac Lab без `isaaclab.sh -i`, который переставляет torch на 2.7.0+cu128; constraints torch 2.5.1 / numpy) и `scripts/install_n0vtla_uv.sh` (venv py3.11, requirements, патч transformers, dinov2, чекпойнт, gate_c_check). RUN.md переписан на uv.
Риски установки: нет ли на машине gcc/g++/make (без sudo не поставить); доступ к github / developer.download.nvidia.com / data.pyg.org / huggingface.co / storage.googleapis.com (токенизатор PaliGemma, gs://big_vision) — всё это видно в preflight.
Следующий шаг: `install_univtac_uv.sh preflight`, затем полная установка и параллельно `install_n0vtla_uv.sh`.

## 2026-11-28 — vk_diag.sh: Vulkan на A100 работает, дело было в дубле ICD
- Хост, не контейнер. Драйвер 550.163.01 из пакетов Ubuntu, `display_mode: Enabled`. Системного `libvulkan.so.1` и `vulkaninfo` нет — используется loader из пакета isaacsim (`omni.gpu_foundation/bin/deps`).
- Два ICD: `/usr/share/vulkan/icd.d/nvidia_icd.json` (из пакета) и `~/.local/share/vulkan/icd.d/nvidia_icd.json` (создан 2026-10-19 кем-то вручную). Оба указывают на `libGLX_nvidia.so.0` → одна A100 видна дважды.
- vk_probe с одним ICD: graphics-очередь есть, **`VK_KHR_ray_tracing_pipeline` / `acceleration_structure` есть**, `vkCreateDevice` → 0. То есть драйвер отдаёт RT-пайплайн и на A100 (официально NVIDIA RTX на ней не поддерживает, но попробовать можно).
- check_rtx_camera с `VK_ICD_FILENAMES=/usr/share/...`: GPU Foundation поднялся (`Active: Yes`), но снова segfault, позже. Перед падением в логе: нет `libGLU.so.1` (не грузится `rtx.neuraylib` — MDL-материалы RTX), нет python-модуля `requests` (`isaacsim.asset.browser`). Трейсбек в сводку не попал.
Сделано: `scripts/univtac_env.sh` (один ICD, LD_LIBRARY_PATH на `external/syslibs`, EULA); rtx_smoke.sh теперь ставит `requests`, докачивает libGLU через `apt-get download` + `dpkg -x` без sudo и печатает трейсбек упавшего потока.
Следующий шаг: повторить `rtx_smoke.sh`. Если segfault останется — смотреть трейсбек; вариант — `RTXCHECK_EXPERIENCE=<лёгкий .kit>` (список печатается в логе). Альтернатива ICD-обходу: удалить свой `~/.local/share/vulkan/icd.d/nvidia_icd.json` (если он ни для чего не нужен).

## 2026-11-28 — rtx_smoke.sh на A100: segfault до вердикта
uv-venv собрался: torch 2.5.1+cu124, isaacsim 4.5.0, CUDA видит A100. Kit упал **до** рендера:
- `[gpu.foundation.plugin] Multiple Installable Client Drivers (ICDs) are found for the same GPU` — один GPU виден дважды (одинаковые UUID и Bus-ID): `nvidia_icd.json` лежит и в `/etc/vulkan/icd.d`, и в `/usr/share/vulkan/icd.d`;
- `Failed to create any GPU devices, including an attempt with compatibility mode` → `GPU Foundation is not initialized` → segfault в `isaacsim.asset.importer.urdf` при сборке UI без устройства;
- попутно: нет `libGLU.so.1` (нужна только iray, для нас не критично), нет X-дисплея (норма для headless).
Вывод: до вопроса «есть ли RT-ядра» не дошли — Vulkan-устройство не создалось вообще. Неясно, причина в дублях ICD (обходится без sudo через `VK_ICD_FILENAMES`) или в A100 как таковой.
Следующий шаг: `scripts/vk_diag.sh` — ICD-файлы, библиотеки, контейнер, ctypes-проба Vulkan (graphics-очередь, расширения `VK_KHR_ray_tracing_pipeline`, `vkCreateDevice`) с каждым ICD по отдельности; при успехе — повтор теста камеры. Если ray tracing-расширений нет — A100 окончательно отпадает для симулятора, ищем RTX-машину.

## 2026-11-19 — setup_server.sh на машине расчётов
GPU: **A100-SXM4-80GB**, драйвер 550.163.01, Ubuntu 22.04.5, 118 ГБ свободно, conda нет. UniVTAC 0dafa10, N0-VTLA 03a0ce4, симлинк адаптера ок.
Проблема: у A100 нет RT-ядер, NVIDIA не поддерживает на ней RTX-рендер Isaac Sim, а UniVTAC нужны камеры и тактильные картинки. Модель N0-VTLA на A100 пойдёт без проблем.
Решено: окружения через uv, conda не ставим.
Следующий шаг: `scripts/rtx_smoke.sh` (uv-venv) — проверить рендер камеры, прежде чем тратить время на полный install.sh. При FAIL: симулятор на машине с RTX, сервер модели можно оставить на A100 (адаптер ходит по `server_addr`).

## 2026-11-19 — репозиторий заведён
Адаптер, скрипты развёртывания и сбора логов перенесены из чата. На реальной машине ещё ничего не запускалось.
Следующий шаг: `bash scripts/setup_server.sh` на машине с GPU, затем установка по `docs/RUN.md`.
