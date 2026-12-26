# ForceVLA на ForceBench

**Условия не как в статье:** вместо датчика силы постоянное среднее из обучения.

| Задача | Успех | 95% интервал | В статье | Не завершились | Ответ модели, с |
|---|---|---|---|---|---|
| Weight Sort | 83/200 = 42% | 35–48% | 35.5% | 0 | 0.44 |

- Weight Sort, что не выполнено в неудачных попытках: box_in_correct_container ×115, box_in_black_container ×90, box_in_blue_container ×86, box_released ×43
- Weight Sort, куда попала коробка: heavy (надо в blue_container): outside_containers ×49, black_container ×26, blue_container ×25; light (надо в black_container): black_container ×60, blue_container ×30, outside_containers ×10
