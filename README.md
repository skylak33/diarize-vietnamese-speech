# Диаризация вьетнамской речи

Система определяет интервалы речи и присваивает каждому интервалу метку говорящего внутри записи. На вход подаётся аудиофайл, на выходе получается [RTTM](https://github.com/nryant/dscore#rttm). Имена участников и образцы их голосов заранее не нужны.

## Установка

Для локального запуска подойдёт Python 3.11. Команды выполняются из корня репозитория. Пример для CPU использует совместимые сборки PyTorch и torchaudio.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "torch<3" "torchaudio<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

В PowerShell активируйте окружение командой `.\.venv\Scripts\Activate.ps1`. Для GPU установите сборки PyTorch и torchaudio под свою версию CUDA. При `--device auto` программа использует доступный GPU или переходит на CPU.

## Запуск на одной записи

Положите запись в `data/example.wav`. Для базового варианта достаточно весов `exps/exp1/model/model_0034.model` из репозитория. Дополнительная контрольная точка `model_0082.model` хранится в Git LFS. Для её загрузки используйте `git lfs pull --include="exps/exp1/model/model_0082.model"`.

```bash
python -m diarize.pipeline data/example.wav --model exps/exp1/model/model_0034.model --output results/example.rttm
```

Если известно точное число участников, можно задать его явно. Для спектральной кластеризации двух голосов выполните

```bash
python -m diarize.pipeline data/example.wav --model exps/exp1/model/model_0034.model --method spectral --n_speakers 2 --output results/example_k2.rttm
```

## Архитектура и методы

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

## Сравнение кластеризаторов

В `data/audio` и `data/reference` должны совпадать идентификаторы аудиозаписей и RTTM. Для каждого запуска используйте новый каталог вывода. Следующая команда печатает план пяти конфигураций без загрузки модели или данных.

```bash
python -m experiments.run_diarization_experiments --experiment clustering_count --audio_dir data/audio --ref_rttm_dir data/reference --output_dir results/clustering --threshold 0.75 --vad_min_silence_ms 200 --seed 42 --dry_run
```

Для выполнения на своих записях уберите `--dry_run`. Параметры примера соответствуют серии ViYT-Diar в таблице ниже. Сводка сохраняется в `results.csv`, сведения о запуске — в `experiment_manifest.json`. Для сравнения проверяйте ревизию кода, контрольную сумму весов, состав записей, настройки VAD и протокол оценки.

### Диагностические результаты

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


[Лицензия проекта](LICENSE.md)
