# ForceVLA на ForceBench

**Условия не как в статье:** seed с 0 (обучающие сцены: 0-199).

| Задача | Успех | 95% интервал | В статье | Не завершились | Ответ модели, с |
|---|---|---|---|---|---|
| Weight Sort | 77/200 = 38% | 32–45% | 35.5% | 0 | 0.44 |

- Weight Sort, что не выполнено в неудачных попытках: box_in_correct_container ×123, box_in_black_container ×97, box_in_blue_container ×91, box_released ×51
- Weight Sort, куда попала коробка: heavy (надо в blue_container): outside_containers ×48, black_container ×26, blue_container ×26; light (надо в black_container): black_container ×51, blue_container ×32, outside_containers ×17
