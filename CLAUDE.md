# CLAUDE.md — fault-tolerant-secure-agg

## Контекст проекта

НИР: «Метод оценки ресурсных издержек защищённого межагентного взаимодействия в ненадёжных средах».

Базовый репозиторий — реализация протокола FTSA (Fault-Tolerant Secure Aggregation, ACSAC 2022, Mansouri et al.). Поверх него добавлен модуль оценки ресурсных издержек для экспериментальной части научной статьи.

**Сценарий:** множество агентов-клиентов вычисляют защищённую сумму своих векторов через сервер-агрегатор без раскрытия индивидуальных вкладов. Среда ненадёжная — агенты отключаются (dropout). Устойчивость обеспечивает пороговая схема Жуа–Либера (TJL).

---

## Структура репозитория

```
fault-tolerant-secure-agg/
├── ftsa/
│   ├── protocols/              # КРИПТОЯДРО — НЕ МЕНЯТЬ
│   │   ├── buildingblocks/     # TJL, IntegerSS, ShamirSS, AES-GCM, PRG, KeyAgreement, VectorEncoding
│   │   ├── ourftsa22/          # Основной протокол FTSA (client.py, server.py)
│   │   └── ccsftsa17/          # Baseline SecAgg (Bonawitz et al., CCS'17)
│   ├── costeval/               # НОВЫЙ КОД — модуль оценки издержек
│   │   ├── metrics.py          # MetricRecorder, @measure, sizeof_msg
│   │   ├── unreliability.py    # DropoutModel: apply_dropout(clients, p, rng)
│   │   ├── cost_model.py       # fit(), predict(), evaluate(), save/load_params/mape
│   │   ├── adaptive_t.py       # select_threshold(n, p, S_star, t_min, cost_params)
│   │   ├── grouping.py         # partition(), выбор оптимального g*
│   │   └── checks.py           # check_correctness(), check_privacy_invariant()
│   ├── benchmarks_costeval/    # НОВЫЙ КОД — драйвер экспериментов
│   │   ├── run_experiments.py  # CLI: python -m ftsa.benchmarks_costeval.run_experiments --config configs/main.yaml
│   │   └── make_plots.py       # fig1–fig7 → results/figures/ (PNG 300dpi + PDF)
│   ├── benchmarks/             # Оригинальные бенчмарки (не трогать)
│   └── jupyter_nbs/            # 6 ноутбуков для проверки протоколов
├── configs/
│   ├── main.yaml               # Полная сетка экспериментов
│   └── fast.yaml               # Быстрый прогон для отладки
├── docs/
│   ├── TZ_для_кодинг_агента_FTSA.md   # Полное ТЗ на доработку
│   ├── REPRO.md                # Команды для воспроизведения результатов
│   └── acsac-submission.pdf    # Статья-аналог
├── results/                    # Артефакты экспериментов (gitignore)
│   ├── raw_metrics.csv
│   ├── summary_table.csv
│   ├── comparison_baseline_vs_proposed.csv
│   ├── cost_model_params.json
│   ├── cost_model_mape.csv
│   ├── checks.csv
│   ├── figures/                # fig1..fig7.{png,pdf}
│   └── RESULTS.md
└── setup.py
```

---

## Среда и зависимости

```bash
# Активировать venv (уже создан)
source .venv/bin/activate

# Зависимости: numpy, pandas, scipy, matplotlib, psutil, pyyaml
# Установка пакета в режиме разработки
python setup.py build && python setup.py install
```

Python >= 3.8 обязателен.

---

## Запуск экспериментов

```bash
# Полный прогон (долго: n_list=[50,100,300,600], m_list=[10000,100000], repeats=3)
python -m ftsa.benchmarks_costeval.run_experiments --config configs/main.yaml

# Быстрый прогон для отладки
python -m ftsa.benchmarks_costeval.run_experiments --config configs/fast.yaml

# Построить графики из готового raw_metrics.csv
python -m ftsa.benchmarks_costeval.make_plots --results results/
```

---

## Параметры конфигурации (configs/main.yaml)

| Параметр | Значение | Описание |
|---|---|---|
| `protocols` | [ftsa_fixed, ftsa_adaptive, ftsa_grouped, secagg] | Режимы прогона |
| `n_list` | [50, 100, 300, 600] | Число клиентов |
| `m_list` | [10000, 100000] | Размерность вектора |
| `p_list` | [0.0, 0.1, 0.3, 0.5] | Вероятность dropout |
| `S_star` | 0.99 | Целевая вероятность успешного восстановления |
| `g_list` | [null, 50, 100] | Размеры групп (null = без групп) |
| `repeats` | 3 | Повторов для усреднения |
| `seed` | 12345 | Для воспроизводимости |
| `energy.P_cpu_watt` | 15 | Мощность CPU, Вт |
| `energy.e_tx_J_per_byte` | 1e-7 | Энергия на байт трафика, Дж/байт |

---

## Модель издержек

**Аналитическая форма:**
```
C_comp(n,m,p,t) ≈ a0 + a1·n + a2·n² + a3·n·m + a4·(p·n)·t
V_comm(n,m,p,t) ≈ b0 + b1·n + b2·n² + b3·n·m + b4·(p·n)·t
E_energy = C_comp · P_cpu + V_comm · e_tx
```

Коэффициенты калибруются регрессией (`numpy.linalg.lstsq`) по `raw_metrics.csv`. Точность модели — MAPE по компонентам T, V, E — сохраняется в `cost_model_mape.csv`.

---

## Адаптивный выбор порога t

`select_threshold(n, p, S_star, t_min, cost_params)` — находит `t* = argmin_t PredictedCost` при ограничении `P(Binom(n, 1-p) ≥ t) ≥ S_star` и `t ≥ t_min`.

---

## Метрики

| Метрика | Обозн. | Как измеряется |
|---|---|---|
| Время раунда | T, с | `time.perf_counter()` вокруг каждой фазы |
| Клиентское время | C_cli, с | время онлайн-фазы на 1 клиента |
| Коммуникационный объём | V, байт | `len(pickle.dumps(obj))` на каждое сообщение |
| Пиковая память | Mem, МБ | `tracemalloc` или `psutil` RSS |
| Успешность восстановления | S, % | доля прогонов с корректным агрегатом |
| Энергозатраты | E, Дж | `C_cli·P_cpu + V·e_tx` |
| Overhead к plaintext | rho, × | T(secure) / T(plain sum) |

---

## Правило №1: криптоядро неприкосновенно

**Нельзя менять:** `ftsa/protocols/buildingblocks/`, `ftsa/protocols/ourftsa22/`, `ftsa/protocols/ccsftsa17/`.

Весь новый код — только в `ftsa/costeval/` и `ftsa/benchmarks_costeval/` как обёртки поверх существующих классов.

---

## Выходные артефакты для статьи

| Файл | Раздел статьи |
|---|---|
| `cost_model_mape.csv` + `fig4` | §7.2 — проверка модели |
| `comparison_baseline_vs_proposed.csv` + `fig1,fig3,fig5` | §7.3 — сравнение издержек |
| `fig2` + `summary_table.csv` | §7.4 — влияние группировки |
| `fig6`, `fig7` | §7.5 — анализ чувствительности |

`RESULTS.md` должен содержать: MAPE по компонентам, среднее Δ_total_cost_% при p∈{0.3,0.5}, выигрыш T_agg от группировки при n=600, диапазон E baseline vs proposed.
