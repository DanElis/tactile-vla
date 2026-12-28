# 20261227_103758_slowfast_insert_hole_n20

## insert_hole

| Модель | Касание | Успех | 95% интервал | В статье | за 300 тактов | за 500 тактов | за 600 тактов | Успех на такте | Досрочно | Чанк / правка, мс | Попытка, с | Не засчитано |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GuidedVTLA | обновляется | нет данных | | | | | | | | | | error ×12 |
| TacForcing | обновляется | нет данных | | | | | | | | | | error ×12 |

- GuidedVTLA, обновляется, ошибка ×12: `RuntimeError('Some marker points are outside the convex hull of the surface vertices!')`
- TacForcing, обновляется, ошибка ×12: `RuntimeError('Some marker points are outside the convex hull of the surface vertices!')`

Такт — 1/120 с. «Досрочно» — неудачи, остановленные правилом задачи (в insert_hole пробирка съехала в захвате больше чем на 4 см). «Не засчитано» — сцены без попытки модели: plan_failed (робот не вышел на старт), error (ошибка), crash (упал симулятор).
