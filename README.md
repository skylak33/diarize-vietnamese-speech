# Диаризация вьетнамской речи

Система определяет интервалы речи и присваивает каждому интервалу метку говорящего внутри записи. На вход подаётся аудиофайл, на выходе получается [RTTM](https://github.com/nryant/dscore#rttm). Имена участников и образцы их голосов заранее не нужны.

**Базовый пайплайн** использует Silero VAD, ECAPA-TDNN и Fixed AHC с порогом 0,65. Он выдаёт одну метку на каждый речевой интервал. **Hybrid** дополнительно использует локальные маски pyannote и может назначить двух говорящих на один интервал. Режимы Hybrid запускаются отдельно.

[Базовый запуск](#базовый-запуск-на-одной-записи) · [Hybrid V2 и V3](#hybrid-v2-и-v3) · [Результаты Hybrid](#результаты-hybrid) · [Оценка RTTM](#оценка-диаризации) · [Тесты](#тесты)

## Установка

Для локального запуска подойдёт Python 3.11. Команды выполняются из корня репозитория. Пример для CPU использует совместимые сборки PyTorch и torchaudio.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "torch<3" "torchaudio<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

В PowerShell активируйте окружение командой `.\.venv\Scripts\Activate.ps1`. Для GPU установите сборки PyTorch и torchaudio под свою версию CUDA. При `--device auto` программа использует доступный GPU или переходит на CPU.

## Базовый запуск на одной записи

Положите запись в `data/example.wav`. Для базового варианта достаточно весов `exps/exp1/model/model_0034.model` из репозитория. Дополнительная контрольная точка `model_0082.model` хранится в Git LFS. Для её загрузки используйте `git lfs pull --include="exps/exp1/model/model_0082.model"`.

```bash
python -m diarize.pipeline data/example.wav --model exps/exp1/model/model_0034.model --output results/example.rttm
```

Если в записи точно два участника, спектральной кластеризации можно передать `--n_speakers 2`.

```bash
python -m diarize.pipeline data/example.wav --model exps/exp1/model/model_0034.model --method spectral --n_speakers 2 --output results/example_k2.rttm
```

### Как работает базовый пайплайн

1. [Silero VAD](diarize/vad.py) выделяет речь в монофоническом сигнале с частотой 16 кГц. Порог равен 0,5, минимальная длительность речи составляет 250 мс, минимальная пауза — 100 мс.
2. [ECAPA-TDNN](models/ecapa_tdnn.py) извлекает нормированные векторы из окон длиной 1,5 с с шагом 0,75 с. Участки короче 0,5 с пропускаются.
3. [Кластеризатор](diarize/cluster.py) группирует окна по голосам. При автоматическом выборе допускается до десяти групп.
4. [Постобработка](diarize/pipeline.py) разделяет перекрытия соседних окон, сглаживает метки и объединяет смежные реплики. Одна метка на момент времени ограничивает точность на одновременной речи. Число голосов в RTTM после сглаживания может уменьшиться.

| Метод | Параметры командной строки | Выбор числа групп |
|---|---|---|
| Fixed AHC | `--method ahc --threshold 0.65` | Разрез дерева по среднему косинусному расстоянию. Чем ниже порог, тем меньше допустимых слияний |
| Adaptive AHC | `--method ahc --count_estimator adaptive_ahc` | Разрез по скачку расстояний слияния |
| Robust Adaptive AHC | `--method ahc --count_estimator adaptive_ahc_robust` | Оценка фоновых зазоров после исключения максимального |
| Spectral | `--method spectral` | Выбор числа групп по силуэту |
| NME-SC | `--method nme_sc` | Поиск связности графа и числа групп по спектральным зазорам |

Базовый режим использует Fixed AHC с порогом 0,65. Полные параметры приведены в [конфигурации](configs/diarization_default.yaml). Для эксперимента с объединением кластеров после AHC предусмотрен отдельный [профиль](configs/diarization_confidence_aware_experimental.yaml), подключаемый через `--config`.

## Hybrid V2 и V3

В каждом окне pyannote нумерует голоса заново. Для сопоставления голосов между окнами Hybrid берёт участки одиночной речи. Энкодер ECAPA-TDNN с весами Old FT 10 (FT10) преобразует каждый такой фрагмент в 192-мерный вектор.

[Consensus](diarize/consensus.py) учитывает, сколько из трёх методов (AHC, VBx-v2 и NME-SC) отнесли пару векторов к одному говорящему. Например, при согласии двух методов из трёх вклад согласия равен 2/3 до взвешивания. Алгоритм объединяет эту оценку с косинусным сходством векторов. По полученной матрице AHC строит итоговое разбиение.

[Селектор](research/hybrid_v2/selection.py) сравнивает разметки, полученные с Silero VAD, нейросетевым VAD и локальными масками. Три цифры в названии [V2](research/hybrid_v2/robust_turns.py) показывают, включены ли по порядку уточнение смен говорящих, восстановление перекрытий и отсечение фона. [V3 Joint](research/hybrid_v2/overlap_gating.py) проверяет, удалось ли сопоставить два локальных голоса с разными участниками записи. При неоднозначном сопоставлении система может пропустить настоящее перекрытие.

| Вариант | Название в результатах | Обработка перекрытий |
|---|---|---|
| V2 101 | `ablation_s1_o0_f1` | Уточняет смены и отсекает фон, восстановление второго голоса отключено |
| **V2 111** | `v2_joint` или `ablation_s1_o1_f1` | Включает все три операции. Основной вариант для сравнения Hybrid |
| V3 Joint | `v3_joint` | Проверяет пару голосов по участкам одиночной речи и локальным маскам |

### Проверка без моделей и аудио

После базовой установки можно проверить логику обработки перекрытий на 15 синтетических сценариях. Среди них есть смена говорящего без перекрытия и короткая реплика поверх другого голоса.

```bash
python -m research.hybrid_v2.v3_synthetic_benchmark --output results/v3_synthetic
```

Сценарии задают промежуточные предсказания напрямую. В `aggregate.json` попадут сводные метрики, в `per_recording.json` — результаты по сценариям, в `trace.json` — решения алгоритма. Для каждой команды Hybrid указывайте новый каталог `--output`.

### Hybrid на одной записи

Установите [зависимости Hybrid](research/hybrid_v2/requirements.txt) и загрузите Old FT 10 через Git LFS. Сохраните локальные веса `pyannote/segmentation-3.0` в `data/segmentation/pytorch_model.bin`. Код проверяет контрольные суммы [сегментации](research/hybrid_v2/segmentation.py) и [энкодера](research/hybrid_v2/assets.py).

```bash
python -m pip install -r research/hybrid_v2/requirements.txt
git lfs pull --include="models/old_fine_tuned_encoder_0010.model"
python -m research.hybrid_v2.predict data/example.wav --segmentation data/segmentation/pytorch_model.bin --weights models --architecture B --backend ahc --output results/hybrid_ahc
```

Без `--assets` код модели ECAPA загружается из коммита `f2a05ea` через `git show`, поэтому нужен клон с историей. По умолчанию используется CPU, для GPU добавьте `--device cuda`. Предсказание сохраняется в `prediction.rttm`, сведения о сопоставлении голосов — в `mapping.json`.

### Полная конфигурация FT10 + Consensus

Для V2 111 и V3 Joint дополнительно нужен архив ECAPA Benchmark. В примере `data/benchmark` указывает на корень архива. В публичный репозиторий эти файлы не входят.

- `ecapa_threshold_sweep_20261209/old_fine_tuned_encoder_0010/` содержит `historical_encoder.py` и `manifest.json`.
- `vbx_v2_20261209/` содержит `frozen.json` и файлы параметров PLDA для Old FT 10 (`.npz` и `.json`) в `plda/mixed_32_0.5_8/`.
- `consensus_diarization_20261210/frozen.json` задаёт параметры Consensus. [Загрузчик](research/hybrid_v2/frozen.py) проверяет хеши манифестов и PLDA.
- [Реализация VBx](experiments/ecapa_backend.py) ожидает отдельное рабочее дерево Git на ветке `research/large-scale-plda-vbx` с совместимыми `research/vbx_research/core.py` и `plda.py`.

```bash
python -m research.hybrid_v2.predict data/example.wav --segmentation data/segmentation/pytorch_model.bin --weights models --assets data/benchmark --architecture select --backend consensus --policy v3_joint --batch 32 --output results/v3_joint
```

Для V2 111 замените `--policy v3_joint` на `--policy v2_joint` и укажите другой каталог вывода. Вариант V2 101 доступен при повторном сравнении по сохранённым признакам.

## Результаты Hybrid

Среди трёх вариантов **V2 111 показал наименьший micro-DER** на 150 диагностических записях при обоих значениях collar. У V3 Joint F1 обнаружения перекрытий оказался ниже на 2,18 п.п. В таблице все значения указаны в процентах. F1 и DER на перекрытиях рассчитаны без collar.

| FT10 + Consensus | micro-DER ↓ без collar | micro-DER ↓ 0,25 с | JER ↓ | F1 перекрытий ↑ | DER на перекрытиях ↓ |
|---|---:|---:|---:|---:|---:|
| V2 101 | 15,474 | 9,115 | 19,789 | 0,00 | 52,36 |
| **V2 111** | **14,966** | **8,693** | **19,344** | **57,66** | **27,21** |
| V3 Joint | 15,060 | 8,798 | 19,658 | 55,48 | 27,29 |

В выборку вошли 100 записей ViYT-Diar, 5 ViNatural, одна длинная запись ELAN, 20 чистых синтетических разговоров, 12 шумовых вариантов ViMD и 12 записей vi-sommelier-v0-oriA. Эти данные неоднократно использовались при разработке, поэтому таблица не даёт независимой оценки качества.

Без длинной записи ELAN micro-DER без collar составил 15,053% для V2 111 и 15,176% для V3 Joint. F1 перекрытий снизился до 37,04% и 28,96% соответственно. Длинная запись заметно влияет на общую оценку перекрытий.

[Модуль оценки Hybrid](research/hybrid_v2/metrics.py) учитывает одновременную речь. Для JER он отдельно сопоставляет говорящих по индексу Жаккара на всей области оценки (UEM) без collar. F1 измеряет совпадение интервалов одновременной речи по времени. DER на перекрытиях учитывает также правильность назначения голосов.

### Повторное сравнение по сохранённым признакам

Для воспроизведения таблицы нужны исходные манифесты, записи и эталоны ECAPA Benchmark, а также результаты подготовительного прогона Hybrid. Задайте `V2_ASSETS` как путь к корню архива, а `V2_OUTPUT` — к каталогу с `neural/`, `controls/`, `vad_controls/`, `cache/` и `interaction/ft10/`. [Локальные настройки](research/hybrid_v2/comparison_config.py) имеют приоритет над переменными окружения.

```bash
python -m research.hybrid_v2.robust_replay --encoder ft10 --v3-overlap --output results/v3_replay
python -m research.hybrid_v2.v3_overlap_audit --replay results/v3_replay --encoder ft10 --output results/v3_overlap
```

Первая команда сравнивает восемь комбинаций компонентов V2 и варианты V3. Она проверяет совпадение V2 111 с `v2_joint` для каждой записи. В `results/v3_replay/ft10/` сохраняются `aggregate.json`, `per_recording.json`, парные разности `v3_paired_deltas.json` и трассы `trace.json`. Вторая команда показывает в `overlap_changes.json`, сколько секунд настоящих и ложных перекрытий добавлено или потеряно.

## Оценка диаризации

Для одной записи укажите эталонный и предсказанный RTTM с одинаковым идентификатором записи.

```bash
python -m eval.der --hyp results/example.rttm --ref data/reference/example.rttm --collar 0.25
```

Для корпуса поместите гипотезы и эталоны в отдельные каталоги.

```bash
python -m eval.der --hyp_dir results/rttm --ref_dir data/reference --collar 0.25 --output results/der.json --csv results/der.csv
```

DER вычисляется как сумма секунд пропусков, ложных тревог и неверного назначения говорящего, делённая на эталонное время всех говорящих. По корпусу сначала суммируются времена. Параметр `--collar` задаёт ширину исключаемой области вокруг эталонной границы в `pyannote.metrics`. Перекрытия учитываются по умолчанию. Флаг `--skip_overlap` задаёт отдельный протокол.

## Сравнение базовых кластеризаторов

В `data/audio` и `data/reference` должны совпадать идентификаторы аудиозаписей и RTTM. Для каждого запуска используйте новый каталог вывода. Следующая команда печатает план пяти конфигураций без загрузки модели или данных.

```bash
python -m experiments.run_diarization_experiments --experiment clustering_count --audio_dir data/audio --ref_rttm_dir data/reference --output_dir results/clustering --threshold 0.75 --vad_min_silence_ms 200 --seed 42 --dry_run
```

Для выполнения на своих записях уберите `--dry_run`. Параметры примера соответствуют серии ViYT-Diar в таблице ниже. Сводка сохраняется в `results.csv`, сведения о запуске — в `experiment_manifest.json`. Для сравнения проверяйте ревизию кода, контрольную сумму весов, состав записей, настройки VAD и протокол оценки.

### DER по корпусам, %

Каждый столбец относится к отдельной серии с collar 0,25 с. Синтетическая выборка из 150 разговоров и смешанная выборка Hybrid из 150 записей различаются по составу.

| Кластеризатор | ViYT-Diar, 100 записей | Синтетика, 150 разговоров | DataHive, 8 разговоров |
|---|---:|---:|---:|
| Fixed AHC | 15,12 | **4,63** | 13,99 |
| Adaptive AHC | 13,77 | 6,89 | 26,20 |
| Robust Adaptive AHC | **13,01** | 8,61 | 31,15 |
| Spectral | 16,65 | 8,51 | 9,97 |
| NME-SC | 19,96 | 20,89 | **9,70** |

- [ViYT-Diar](https://huggingface.co/datasets/tuanduy1612/ViYT-Diar) использовался при выборе параметров. В серии `c32530b` минимальная пауза VAD составляла 200 мс.
- [Синтетические разговоры](configs/synthetic_vietnamese_benchmark.json) составлены из отдельных реплик без намеренного наложения голосов. Представлена отложенная часть серии `7c0b94d`.
- [DataHive](configs/natural_vietnamese_benchmark.json) содержит в этом опыте только двух участников на запись. В серии `0c87d4d` границы эталона получены автоматически по раздельным каналам, минимальная пауза VAD составляла 100 мс.

Robust AHC снизил DER на ViYT-Diar и увеличил его на двух других наборах. Правильное количество кластеров само по себе не гарантирует, что реплики распределены между говорящими верно. Результаты относятся к указанным историческим сериям.

## Тесты

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Для обучения и оценки в Kaggle доступны ноутбуки [ECAPA-TDNN](kaggle/ECAPA_Kaggle.ipynb) и [ViYT-Diar](kaggle/ViYT_Diar_DER.ipynb).

[Лицензия проекта](LICENSE.md)
