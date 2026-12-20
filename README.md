# Практика №3. Визуомоторный Behavior Cloning (Franka Panda, PandaPickCube)

Артефакты - https://drive.google.com/drive/folders/1Yr6rZcPDgHXJ2KbGpvaHhG6wv2tgN32h?usp=sharing

## Кратко

Реализован полный BC-пайплайн для задачи pick-and-place в MuJoCo: запись
LeRobotDataset v3, разбор и визуализация демо-эпизода, шаг обучения BC-модели
(ResNet-18 + MLP) и closed-loop rollout-оценка. Использованы готовые датасеты и чекпоинты из `practice3-pr-files/`.

## Реализация

- `collect_data.py` - схема `features` и словарь `frame` в `LeRobotWriter`.
- `visualize_episode.py` - вывод форм и действий демо-эпизода, сохранение кадров.
- `train_bc.py` - `train_step`: `zero_grad -> forward -> MSE -> backward -> step`.
- `inference.py` - `run_episode_bc`: HWC `uint8` -> CHW `float32 / 255`, `no_grad`, `env.step`.

Демо-эпизод: `dataset/demo/episode_0000.npz` - 28 шагов, `obs (28, 84, 84, 3)`,
`actions (28, 8)`, `success=1`.

## Обучение

| Метрика                                    |    bc_1k |   bc_10k |
| ------------------------------------------ | -------: | -------: |
| Финальный train loss (эпоха 100)           | 0.001719 | 0.001719 |
| Финальный eval loss (`last.pt`, эпоха 100) | 0.034411 | 0.018183 |
| Лучший eval loss (`best.pt`)               | 0.033987 | 0.018064 |
| Эпоха лучшего eval loss                    |       92 |       97 |

## Rollout-оценка (`seed=999`, 50 эпизодов)

| Модель | Вход | Объём данных | Лучший eval loss | Финальный eval loss | SR | Типичные ошибки |
|---|---|---|---:|---:|---:|---|
| `bc_1k` | Image 84x84 | 1000 эпизодов (44 670 кадров) | 0.03399 | 0.03441 | 33/50 (66.0%) | 15x `cube dropped after lift`, 2x `cube not lifted` |
| `bc_10k` | Image 84x84 | 10 000 эпизодов (456 149 кадров) | 0.01806 | 0.01818 | 40/50 (80.0%) | 8x `cube dropped after lift`, 2x `target not reached` |
| `rl_expert` | Privileged state | N/A | N/A | N/A | 49/50 (98.0%) | 1x `cube not lifted` |

## Выводы

- Рост данных даёт затухающий эффект: x10 данных -> SR 66% -> 80%, а не x10.
- Eval loss - open-loop метрика мониторинга, SR - closed-loop качество. Меньший eval loss не гарантирует лучший rollout из-за distribution shift и накопления ошибок, при равном eval loss доверять следует SR.
- `rl_expert` выше (98%), так как получает privileged state с точными координатами, сравнение с BC по SR некорректно как сравнение равных входов, а reward/loss эксперта несравнимы с BC eval loss.
- Типичная ошибка BC - потеря куба после подъёма (`cube dropped after lift`), ошибки на критическом шаге захвата/удержания губят эпизод.
