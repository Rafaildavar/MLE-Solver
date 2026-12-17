# История кода

[К исследованию](README.md) · [Манифест снимков](snapshots.json) · [Разница v4.1 и v5.1](https://github.com/Rafaildavar/MLE-Solver/compare/90b9c2ec57ddbaf6df64e2a167238aa9d3719319...d49db57204d7f82cabb53c9521e459371080c7e4)

Пилот [25 ноября](2026-11/pilot.csv) предшествует самостоятельному солверу. С 30 ноября код сохранился в каталогах отдельных опытов. Из них **17 декабря 2026 года** собрали историю Git. Даты в таблице относятся к опытам. Время коммита показывает момент импорта. Оригинальные промежуточные коммиты и авторство отдельных правок по таким материалам восстановить нельзя.

| Дата 2026 | Что проверяли | Изменения | Код на этом этапе |
|---|---|---|---|
| 30.11 | [Самостоятельный запуск на таблицах и кривых обучения](2026-11/first-solver.csv) | [`a6c3e59`](https://github.com/Rafaildavar/MLE-Solver/commit/a6c3e59b1fa20329069b272fb2bacdec157c02e9) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/a6c3e59b1fa20329069b272fb2bacdec157c02e9/solver) |
| 30.11 | [Сравнение четырёх конфигураций Qwen](2026-11/model-comparison.csv) | [`2e59c29`](https://github.com/Rafaildavar/MLE-Solver/commit/2e59c29d0015d3d8b6ed0e01380c960a4f9fcd98) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/2e59c29d0015d3d8b6ed0e01380c960a4f9fcd98/solver) |
| 30.11 | [Восстановление после сбоя планировщика](2026-11/reliability.md) | [`ef276e9`](https://github.com/Rafaildavar/MLE-Solver/commit/ef276e9917d2d659e9f410e6f761e20b81c60c45) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/ef276e9917d2d659e9f410e6f761e20b81c60c45/solver) |
| 30.11 | [Уточнение рецепта, смеси моделей и прогноз ошибки](2026-11/refinement.md) | [`122b060`](https://github.com/Rafaildavar/MLE-Solver/commit/122b0605d4958ccb0b3614865f8cfbf16e6a50d4) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/122b0605d4958ccb0b3614865f8cfbf16e6a50d4/solver) |
| 02.12 | [Сбой до первой успешной проверки на dev](2026-12-02/recovery.md) | [`ad1988a`](https://github.com/Rafaildavar/MLE-Solver/commit/ad1988a41224539108aadc05ceff88378afc4c28) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/ad1988a41224539108aadc05ceff88378afc4c28/solver) |
| 02.12 | [Поиск конфигурации с обратной связью](2026-12-02/search.md) | [`5110b04`](https://github.com/Rafaildavar/MLE-Solver/commit/5110b04b2affbde3d4cd69882d74bde1a14730f3) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/5110b04b2affbde3d4cd69882d74bde1a14730f3/solver) |
| 02.12 | [Гипотеза и направление изменения до каждой пробы](2026-12-02/hypotheses.csv) | [`48b4a6b`](https://github.com/Rafaildavar/MLE-Solver/commit/48b4a6b1ac4793530b590029500a77227f6b9561) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/48b4a6b1ac4793530b590029500a77227f6b9561/solver) |
| 02.12 | [Запись и повтор обращений к планировщику](2026-12-02/trace-replay.csv) | [`6b1fc76`](https://github.com/Rafaildavar/MLE-Solver/commit/6b1fc7600c34d352a2dd0c665cc68a774984f159) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/6b1fc7600c34d352a2dd0c665cc68a774984f159/solver) |
| 02.12 | [Воспроизведение и устойчивость выбора по группам](2026-12-02/contests.md) | [`b2eb4f9`](https://github.com/Rafaildavar/MLE-Solver/commit/b2eb4f92625a11988e8e9f1b3d60703436f65cfd) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/b2eb4f92625a11988e8e9f1b3d60703436f65cfd/solver) |
| 02.12 | [Поиск программы с обратной связью](2026-12-02/forecasting.json) | [`c9e1ab4`](https://github.com/Rafaildavar/MLE-Solver/commit/c9e1ab4c7761efd3ff68f1c3bdbcb6341e9ed42b) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/c9e1ab4c7761efd3ff68f1c3bdbcb6341e9ed42b/solver) |
| 08.12 | [Резервный рецепт при ошибке переобучения](2026-12-08/refit/RESULTS.md) | [`d7ad836`](https://github.com/Rafaildavar/MLE-Solver/commit/d7ad83654eda2901636e8d115d7c6266f4369a3b) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/d7ad83654eda2901636e8d115d7c6266f4369a3b/solver) |
| 08.12 | [Пять проверок для таблиц](2026-12-08/tabular/RESULTS.md) | [`2cb7fb1`](https://github.com/Rafaildavar/MLE-Solver/commit/2cb7fb1267c3fef5e7a378eb7635dad2b4aee10d) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/2cb7fb1267c3fef5e7a378eb7635dad2b4aee10d/solver) |
| 08.12 | [Улучшения в трёх режимах с обратной связью](2026-12-08/cycle/RESULTS.md) | [`fa9e177`](https://github.com/Rafaildavar/MLE-Solver/commit/fa9e177f24b0a1b79d584d829f3b194202b593c6) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/fa9e177f24b0a1b79d584d829f3b194202b593c6/solver) |
| 08.12 | [Метод и контроль зафиксированы до измерения](2026-12-08/ablation/RESULTS.md) | [`9bfeb12`](https://github.com/Rafaildavar/MLE-Solver/commit/9bfeb121da04a8f9db2ca4a4c4e47301aed4a17c) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/9bfeb121da04a8f9db2ca4a4c4e47301aed4a17c/solver) |
| 08.12 | [Повторное использование контроля, прерывания и калибровка](2026-12-08/recovery/decisions.json) | [`07b1d4b`](https://github.com/Rafaildavar/MLE-Solver/commit/07b1d4ba38f145ad6a417e3c62f6acfb10f66add) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/07b1d4ba38f145ad6a417e3c62f6acfb10f66add/solver) |
| 10.12 | [Десять опытов с программами, поиском и таблицами](2026-12-10/RESULTS.md) | [`db67bd1`](https://github.com/Rafaildavar/MLE-Solver/commit/db67bd19f0117ee6ca72da8f053bddfb838eda91) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/db67bd19f0117ee6ca72da8f053bddfb838eda91/solver) |
| 12.12 | [v4.1 · Проверяемый результат, новые модели для таблиц](v4.1/) | [`90b9c2e`](https://github.com/Rafaildavar/MLE-Solver/commit/90b9c2ec57ddbaf6df64e2a167238aa9d3719319) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/90b9c2ec57ddbaf6df64e2a167238aa9d3719319/solver) |
| 15.12 | [v5.1 · Разбиения, изменения программ и проверка чисел](v5.1/) | [`d49db57`](https://github.com/Rafaildavar/MLE-Solver/commit/d49db57204d7f82cabb53c9521e459371080c7e4) | [solver/](https://github.com/Rafaildavar/MLE-Solver/tree/d49db57204d7f82cabb53c9521e459371080c7e4/solver) |

## Как проверить происхождение

В [snapshots.json](snapshots.json) поле `archive` указывает относительное имя исходной серии, `files` перечисляет перенесённые файлы, `modules` содержит SHA-256 рабочих модулей после импорта. Ранние каталоги иногда включали только часть модулей. Для остальных файлов сохранено состояние предыдущего снимка. С 10 декабря файлы кода сверены с полным набором соответствующей сборки.

Для повторного сравнения используются снимки последних двух версий. Короткая история изменений и пример просмотра отдельного модуля доступны из корня обычного клона.

```bash
git log --reverse --oneline -- solver/run.py
git diff --stat 90b9c2e d49db57 -- solver
git show 90b9c2e:solver/run.py
```

В [сценарии повтора](../reproduce/) контроль извлекается по **полному** идентификатору и проверяется до исполнения. Снимки содержат исходный код солвера. Среда конкурсов, приватные данные и закрытые журналы в них не включены.
