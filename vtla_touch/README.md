# vtla_touch: распределение ожидаемого касания

**Текущий этап 1 на OpenViTac** описан в [отдельной инструкции](../docs/OPENVITAC_STAGE1.md).
Серверная проверка запускается из корня через `bash scripts/openvitac_stage1.sh pilot`.
Ниже сохранён архив старого эксперимента на собственной симуляции. Его данные и результаты в новый протокол не входят.

## Архив

Модель до контакта предсказывает не одно касание, а несколько возможных исходов с вероятностями.
Написан этап 1: симуляция, медленная ветка, `loss_touch`, проверка прогнозов. Состояние — `reports/stage_1.md`.

## Запуск (на сервере, из корня репозитория)

    git pull
    bash scripts/run_vtla_touch.sh

Делает всё по порядку: `env` (venv `external/venvs/vtla_touch`), `test`, `smoke` (короткая проверка всей цепочки),
`tau` (подбор на валидации), `final` (5 seed, K = 6 и K = 1), `eval` (критерии и графики).
Результаты — в `runs/<время>_vtla_touch_stage1/`: `run.log`, `tau.json`, `forecast.json`, `forecasts.png`,
`calibration.png`, у каждого запуска свой `config.yaml` и `train.log`. Веса (`model.pt`) в git не идут.
Продолжить прерванное: `RESUME=<время> bash scripts/run_vtla_touch.sh tau final eval`.

Пороги и размеры — в `configs/default.yaml`.
