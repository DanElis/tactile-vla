# Журнал прогонов

Новые записи сверху. Формат: дата, что запускали (коммит, конфиг), результат, вывод, что делаем дальше.

---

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
