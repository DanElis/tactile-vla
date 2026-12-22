# Бенчмарки: лучшие результаты и запас (на 2026-12-22)
Успех, %. Числа — из статей и официальных таблиц, у нас не воспроизводились. UniVTAC — отдельно в UNIVTAC_SOTA.md.
«Обученная» — политика, обученная на демонстрациях (VLA/WAM/DP). «Агент» — большая языковая модель (GPT-6 Astra и т.п.), которая управляет роботом или пишет код; обычно без дообучения, но дорого/медленно и часто на малом числе попыток. Сравнивать их в одной колонке нельзя.

## Сводка
| Бенчмарк | Лучшая обученная | π0.5 | Лучший агент | Запас у обученных |
|---|---|---|---|---|
| LIBERO | ~99.5 | — | — | нет |
| LIBERO-Plus | 94.8 | 85.7 | — | почти нет |
| RoboTwin 2.0 | 94.3 clean / 87.4 random | 70.7 / 46.0 | — | мало |
| UniVTAC | 93.0 | 41–50 | 93.8 (10 seed/задача) | мало |
| RoboMME | 64–82, 87.5 с 10× данных | — | 99.6 | средний |
| OpenViTac | 77.1 | 48.6 | 94.6 (148 эпизодов) | средний |
| Bench2Dex | 69.3 | 27.4 | 80.3 | средний |
| RoboCasa365 | 62.1 | 16.9 | 77.1 (рейтинг) | большой |
| RoboDojo | 45.8–56.7 | 6.9 | 87.5 | большой |
| ForceLab | 52.4 | — | — | большой |
| Tabero | 86 крепко / 52 нежно | — | — | большой на «нежно» |
| NeoSim | 50.8 | 45.8 | — | большой |
| ForceBench | 35.3 | 23.3 | 87.5 (10 эп./задача) | очень большой |
| TacMind-Bench | 34.1 | 22.5 | — | очень большой |

## Касание и сила
**ForceBench** (2610.19604, 8 задач, 200 эп.): Prompt Fusion 35.3; Dual-Path 35.1; Temporal Prompt 32.6; Token Fusion+Pred 26.3; Token Fusion 23.6; π0 23.3; π0.5 23.3; Cross-Attention 22.1; ForceVLA 21.9; ForceFlow 6.9. Агенты (2611.21099, 10 эп./задача): Astra + ForceHarness 87.5, Astra без силы 70.0.
**ForceLab** (2612.28978, 8 задач): DP Multi-Step MoE 52.4; DP Single-Step MoE 40.9; GR00T N1.7 Multi-Step MoE 39.1; DP без силы 28.0; GR00T без силы 15.6.
**TacMind-Bench** (2611.00455, 28 задач, обычные / изменённые условия): TacMind-0 34.1 / 20.2; OpenDM 27.7 / 18.1; OpenPi0.5 22.5 / 17.7; ACT 19.1 / 5.6; N0-VTLA 11.8 / 8.2.
**OpenViTac** (2610.10384, 11 задач): Contact-WAM 77.1; OpenVTLA 68.7; FTP-1 61.2; InternVLA-A1.5 51.5; π0.5 48.6; FastWAM 37.4; LingBot-VA 29.4. На 8 задачах: EvoTac-VLA 70.2 (OpenVTLA там же 65.5). Агент: ToaSt + Fable 94.6, ToaSt + Astra 81.8–83.2.
**Bench2Dex** (2609.15726, 26 задач, среднее по 4 режимам): TouchWAM 69.3; UniTacWAM 65.4; ME-Dex 1.5 58.6; WorldScape 2.5 51.8; GigaWorld-Policy-0.6 51.4; Mora V0 33.2; GR00T N1.7 + касание 29.7; π0.5 27.4; ACT 18.1; DP 4.6. Агенты: GrimoDex 80.3, PyRUA-Dex 60.6.
**NeoSim** (12 задач): N0-VTLA 50.8; N0-TWAM 49.4; π0.5 45.8; LingBot-VA 32.1; Xiaomi-Robotics-0 23.4; StarVLA-α 23.2; InternVLA-A1 8.6.
**Tabero** (2605.27886, крепко / нежно): Field+FS 86 / 52; Force E+FS 84 / 49; Img+FS 87 / 48; только FS 82 / 45; Field 40 / 1; без касания 0 / 0. Внешние модели на нём не нашли.
**ManiFeel** (2505.18472): общего среднего нет; peg insertion 14 (зрение) → 40 (+ поле сил), gear 63 → 66, ball sorting 57 → 72 (+ тактильная картинка).
**ContactBench 1.0** (2610.24512, реальный робот, 30 попыток): гайка π0.5 14/30, FTP-1 14/30, DP 8/30, RDP 0/30; зарядка 6 / 4 / 2 / 4; дверная ручка 29–30 у всех.

## Общие
**LIBERO**: SPAR-9B 99.55; AuxGeoWAM 99.25; Cosmos-Latent-Policy 99.1.
**LIBERO-Plus** (таблица 2611.24938): Phoenix 94.8; InternW0-Δ 92.8; Qwen-RobotManip-Context 91.4; π0.5 85.7; ABot-M0 80.5; OpenVLA-OFT 69.6; π0 53.6; OpenVLA 15.6.
**RoboTwin 2.0** (официальная таблица, clean / random): Noe-0-Preview 94.3 / 87.4; HumanWAM-Goal 92.7 / 86.5; CloudRobo-WM 95.3 / 82.7; Motubrain 2.0 91.4 / 83.2; Awomo-0.6 88.2 / 84.8; π0.5 70.7 / 46.0; π0 46.4 / 16.3.
**RoboCasa365** (официальная таблица, 17.12.2026): агенты HexaShell 77.1, Cog-WM LHMM 65.2; обученные Motubrain 2.0 62.1; Axiom-0 61.6; Innata-0-WAM 61.0; Xiaomi-Robotics-1 57.4; GR00T N1.7 29.8; π0.5 16.9; π0 14.8; DP 6.1. Вне таблицы EmbodiMind заявляет 97.2 (2612.33875).
**RoboDojo** (официальная таблица, 21.12.2026, доля успехов): HexaShell 87.5; HyperBrain-RSI 86.1; KnowinAgent-Uni Lite 83.7 (верх таблицы — в основном агентные системы); GO-3 Nano Preview 56.7 (тип в таблице не указан); PhysBrain-1.5-VLA-3B 45.8; GigaBrain-0.8-WAM 39.4; VPP2 32.3; GPT-6 Astra напрямую 20.4; π0.5 6.9; π0 1.5.
**RoboMME** (память, числа из статей): LTM-π 87.5 (10× данных) / 58.5; EvoMem-VLA 82.0; MemE-WAM 69.5; EventSync 64.5; Ledger 64.3; FrameSamp+Modul 44.5; человек 90.5. Агенты: GigaEvo-Robotics 99.6; Astra + GroundSG 97.1; Astra напрямую 92.1.
