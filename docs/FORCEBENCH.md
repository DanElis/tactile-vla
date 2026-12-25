# ForceVLA на ForceBench: установка и прогон
ForceBench — 8 заданий, где важна сила (сортировка по весу, кран, ручка плиты, гайка). ForceVLA — модель, которая видит две камеры, положение руки и 6 чисел силы/момента на запястье. Прогоняем готовые веса авторов бенчмарка, ничего не обучая.

## Команды (на сервере, в tmux)
1. `git pull && bash scripts/install_forcebench_uv.sh 2>&1 | tee runs/fb_install.log` — всё ставит и проверяет. Старый UniVTAC не трогает.
2. `bash scripts/run_forcebench_forcevla.sh weight_sort` — первая задача, 10 попыток.
3. Остальные веса (~74 ГБ): `FB_TASKS="rattle_sort faucet_turn faucet_force_turn stove_turn_on stove_press_turn nut_thread" bash scripts/install_forcebench_uv.sh ckpt`
4. `N=20 bash scripts/run_forcebench_forcevla.sh all` — 7 задач по 20 попыток.
5. `git add runs && git commit -m "run: ForceVLA на ForceBench" && git push`

Упавший шаг установки можно повторить отдельно: `bash scripts/install_forcebench_uv.sh smoke`.
Результат: `runs/<время>_forcebench_forcevla_nN/summary.md`, видео — в `<задача>/videos/` (в git не идут).

## С чем сравнивать (ForceVLA в статье, 200 попыток)
Weight Sort 35.5%, CoM Sort 45.5%, Faucet Turn 12.5%, Faucet Direction 14%, Stove Turn 10%, Stove Press 12%, Nut Thread 26%. Среднее по 8 задачам 21.9%.
При 10–20 попытках разброс большой: 7/20 = 35% значит «где-то от 18 до 57%».

## Что известно и что нет
- Isaac Sim 6.0.1 официально не поддерживает карты без RT-ядер (A100, H100) и проверен NVIDIA на драйвере 595. Но авторы ForceBench проверяли все 8 задач на H200 (тоже без RT-ядер) с драйвером 560.35. У нас A100 и драйвер 550.163 — **работает** (2026-12-25: weight_sort, 10/10 попыток завершились, успех 4/10).
- Весов ForceVLA для Drawer Pull авторы не выложили, поэтому задач 7, а не 8.
- Сами авторы пишут, что проценты статьи по выложенному коду заново не воспроизводили.
- Штатный `serve.py` требует файл `forcebench_identity.json`, которого у выложенных весов нет. Наш `forcebench_serve_forcevla.py` берёт ту же модель и преобразования без этой проверки; целость весов проверяется по SHA256SUMS.
- Рецепт (снимок кода) для весов авторами не подтверждён; численно снимки одинаковы.
- Faucet Direction сейчас считается по правилу статьи; в открытом PR №3 авторы ужесточают проверку успеха ещё нескольких задач — мы на версии 31acf73, без него.
- Видео — повтор записанных действий, исход может немного отличаться от исходной попытки.
