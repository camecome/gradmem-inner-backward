# Ускорение inner backward в GradMem

В [GradMem](https://arxiv.org/abs/2603.13875) модель записывает контекст в несколько токенов памяти. На этапе WRITE она восстанавливает текст, вычисляет градиент ошибки по памяти и обновляет её. На этапе READ модель отвечает на запрос, имея доступ к обновлённой памяти. Поэтому даже при инференсе с замороженными весами нужен обратный проход.

В этом проекте я оптимизировал часть обратного прохода через GELU и вторую проекцию MLP в GPT-2. На GTX 1080 Ti вариант **cuBLAS + Triton** ускорил отдельную операцию в **2,13 раза**, весь inner backward в **1,17 раза**, а инференс в **1,06 раза**. На полном инференсе быстрее всех оказалась встроенная `F.gelu`.

## Результаты

Ускорение относительно исходного `gelu_new` из Transformers. Для каждого размера входа я разделил медиану времени оригинала на медиану времени выбранной реализации, затем взял медиану этих отношений по 16 размерам. Значение ниже 1 означает замедление.

| Реализация | GELU + c_proj, backward | Inner backward | Инференс |
|---|---:|---:|---:|
| PyTorch · `gelu_new` | 1,000× | 1,000× | 1,000× |
| Triton | 0,443× | — | — |
| Triton + autotuning | 0,935× | — | — |
| cuBLAS + Triton | 2,126× | 1,169× | 1,059× |
| PyTorch · `F.gelu(approximate="tanh")` | 2,128× | 1,173× | 1,133× |
| `torch.compile` · `cudagraphs` | 0,988× | 0,997× | 0,979× |

Обе версии с матричным умножением на Triton проверены только на отдельной операции. В GradMem я встроил cuBLAS + Triton, `F.gelu` и `torch.compile` во все 12 блоков GPT-2.

![Время inner backward и инференса и ускорение относительно оригинала](results/gradmem/benchmark.png)

[Графики отдельной операции](results/operation/benchmark.png) · [Замеры операции](results/operation/summary.csv) · [Замеры GradMem](results/gradmem/summary.csv) · [Численная корректность](results/gradmem/correctness.csv)

## Как воспроизвести

Чтобы пересчитать таблицу по сохранённым медианам, достаточно Python 3.11. Все команды выполняются из корня репозитория.

```bash
git clone https://github.com/camecome/gradmem-inner-backward.git
cd gradmem-inner-backward
python3.11 summarize.py
```

### Окружение для новых замеров

Я использовал Linux x86-64, NVIDIA GeForce GTX 1080 Ti с 11 ГБ памяти, Python 3.11, PyTorch 2.6.0 с CUDA 12.4 и Triton 3.2.0. Для запуска нужны драйвер NVIDIA, Bash, curl и sha256sum. На время замеров лучше освободить GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash prepare_gradmem.sh
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TRITON_INTERPRET
```

[Скрипт подготовки](prepare_gradmem.sh) скачивает [исходный код GradMem](https://github.com/yurakuratov/gradmem/blob/9aa98cbe45e9881775debdab965772ff10584f62/grad_memgpt.py) и [веса GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) в `external/` и проверяет SHA-256. В локальной копии GradMem он убирает импорт `attn_double_bwd`. Для eager attention эти ядра не нужны. Для замеров отдельной операции скачивать модель не требуется.

### Быстрая проверка

Первая команда проверяет градиент по входу GELU, в том числе на размерах, которые не делятся на размер блока. Следующие две запускают оба эксперимента на одном размере входа. Для оценки ускорения используйте полный прогон.

```bash
python check_correctness.py
python benchmark.py --compile-backend cudagraphs --batches 2 --contexts 128 --warmup 5 --repeats 24 --output runs/quick/operation
python benchmark_gradmem.py --compile-backend cudagraphs --batches 2 --contexts 128 --warmup 5 --repeats 24 --output runs/quick/gradmem
python summarize.py runs/quick
```

### Полный эксперимент

```bash
python benchmark.py --compile-backend cudagraphs
python benchmark_gradmem.py --compile-backend cudagraphs
python summarize.py runs
python plot_benchmark.py
python plot_gradmem.py
```

Весь эксперимент на GTX 1080 Ti занял около трёх часов. Перед замерами на каждом размере скрипты сверяют результаты с PyTorch. Чтобы выполнить только проверку, добавьте `--check-only` к соответствующей команде бенчмарка.

Новые результаты попадают в `runs/operation/` и `runs/gradmem/`. В каждом каталоге будут параметры запуска (`metadata.json`), отдельные измерения (`timings.csv`), сводка с p10, медианой и p90 в миллисекундах (`summary.csv`) и график (`benchmark.png`). Повторный запуск перезапишет эти файлы. Для отдельного прогона укажите `--output` у бенчмарка и тот же путь в `--results` у скрипта построения графиков. Опубликованные результаты в `results/` сохранятся.

## Что именно измеряется

В обоих экспериментах используются FP32 без TF32, seed 143, батчи 1, 2, 4, 8 и длины контекста 64, 128, 256, 512. К каждому тексту добавляются 8 токенов памяти. На каждую реализацию и размер входа приходится 100 прогревов и 1000 замеров. Порядок реализаций чередуется. Компиляция и подбор параметров Triton проходят до замеров.

- [Отдельная операция](benchmark.py). Случайные тензоры, размерности MLP 3072 и 768. В прогоне с `torch.compile` все реализации строят новый граф перед каждым backward. CUDA Events охватывают только вычисление градиента по входу GELU.
- [Inner backward](benchmark_gradmem.py). CUDA Events вокруг `torch.autograd.grad` в GradMem измеряют вычисление градиента WRITE-loss по памяти через всю модель.
- **Инференс**. Время вызова GradMem через `perf_counter` с синхронизацией CUDA на границах. Входы уже на GPU. Измеряется один WRITE с шагом SGD 0,4 и один READ до получения логитов по однотокенному запросу, без генерации продолжения.

Веса GPT-2 предобучены и заморожены. Память и WRITE-head инициализируются по коду авторов, без метаобучения. Входы — случайные токены без паддинга. Каждый вызов начинается с одной и той же исходной памяти. Эксперимент оценивает скорость и численное совпадение, качество ответов здесь не измерялось.

## Реализации

Для `Y = GELU(U) @ W + b` нужен градиент `dU = (dY @ W.T) * GELU′(U)`.

- [Triton](kernel.py) выполняет матричное умножение и умножение на производную GELU в одном ядре. Базовый блок — 32 × 64 × 32. При autotuning Triton выбирает из 22 комбинаций размеров блока и числа варпов.
- **cuBLAS + Triton** оставляет матричное умножение cuBLAS. Triton вычисляет производную GELU и умножает на неё промежуточный результат на месте. [Обёртка для GPT-2](gradmem_mlp.py) сохраняет исходный forward. Вариант с `F.gelu` меняет и forward, и backward.
- **torch.compile** компилирует `proj(gelu_new(u))` с `fullgraph=True` и `dynamic=False`. На этой карте Inductor из PyTorch 2.6.0 потребовал compute capability от 7.0, у GTX 1080 Ti — 6.1. Поэтому в таблице приведены результаты [backend cudagraphs](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler.html). На совместимой карте можно отдельно запустить оба бенчмарка с `--compile-backend inductor`.

## Численная корректность

Для `dU`, WRITE-loss, градиента памяти и обновлённой памяти используется `torch.testing.assert_close` с `atol=1e-5` и `rtol=1e-4`. В GradMem дополнительно проверяется относительная L2-ошибка каждого выходного тензора, включая логиты, с порогом `1e-4`.

У cuBLAS + Triton максимальная абсолютная ошибка градиента памяти составила `2.38e-6`, обновлённой памяти — `9.54e-7`. На всех 16 размерах проверенные реализации GradMem выбрали те же top-1 токены, что и оригинал.
