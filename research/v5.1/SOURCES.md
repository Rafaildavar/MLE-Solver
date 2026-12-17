# Откуда взялись гипотезы и данные

[Хронология](../README.md) · [Данные выпуска](README.md)

> Архивная запись. Показатели и выводы сохранены. Ссылки на внутренние рабочие каталоги и команды, требующие полного архива, опущены.

[Отчёт](RESULTS.md)

Проверено 15 декабря 2026 года. Внешние публикации использованы для постановки технических вопросов. Все приведённые в отчёте значения метрик и времени получены локально. Номера Q, S, R, C, E, W и P относятся к [плану](PLAN.md) и дополнениям. Каждая проверка начинается с уже поставленной задачи.

## Как проверять работу агента

| Отправная точка | Что из этого проверили здесь |
|---|---|
| [MLE-bench](https://arxiv.org/abs/2410.07095), [TabArena](https://arxiv.org/abs/2506.16791) | Оценивать готовую программу на скрытой части, учитывать затраты и отделять повторы от независимых задач. Здесь сравниваем локальные версии при зафиксированных ответах. Проценты медалей и места в публичных таблицах к этой работе неприменимы. |
| [AIDE](https://arxiv.org/abs/2502.13138) | В опытах C1–C5 локальную правку привязываем к родительской программе, гипотезе и измерению. Полный поиск AIDE не запускали. [Протокол](protocols/CODE.md) |
| [Hyperband](https://arxiv.org/abs/1603.06560) | В R1 проверяем перенос ранжирования между двумя ступенями. Для шести проб применён один короткий последовательный отсев. [Сравнение с расписаниями той же длины](protocols/EQUAL.md) |
| [Assembling Insights for Agentic Machine Learning Engineering Systems](https://arxiv.org/abs/2610.04927), [ML-Master 2.0](https://arxiv.org/abs/2601.10402) | Появляется вопрос, переносится ли из траекторий информация о полезных шагах. В E7 разделены семейство исходной задачи, время появления и происхождение ответа. В [P1](protocols/TRACE-TRANSFER.md) у порядка, выученного по успешным шагам, есть контроль, который видит те же шаги без оценки полезности. |
| [Описание mle-traj-v1 на Hugging Face](https://huggingface.co/datasets/jerryyan/mle-traj-v1) | Доступ к файлам предполагает вход и принятие условий. В карточке набора 622 траектории по семи соревнованиям. В их числе 189 путей из 13 деревьев MLEvolve. Поле `score` содержит отложенную оценку. Использовать его как dev недопустимо. Условия я не принимал, записей из этого источника в опытах нет. |
| [The Placebo Improvement](https://arxiv.org/abs/2612.02507), [The Silent Failures in Agentic Data Science](https://arxiv.org/abs/2610.14115) | В C5 проверяем пустую правку и совпадение исходных программ, отдельно сохраняем измеренную ничью разных реализаций. В E1 и E2 не принимаем пересечение групп или времени за допустимую оценку. [План проверок](protocols/EVIDENCE.md) |
| [Copanion](https://arxiv.org/abs/2612.04936), [AutoResearch Arena](https://arxiv.org/abs/2612.10395) | Сохраняем связь результата с вопросом, кодом опыта и оценщиком. В E3, E4 и E9 проверяем расчёты и промежуточный статус. Эти источники служат ориентирами для проверки, рейтингов других агентов здесь нет. |

Публикации на arXiv использованы в авторских версиях. Реализация проверки программ опирается на [синтаксические деревья Python](https://docs.python.org/3/library/ast.html). Сравнение деревьев охватывает ограниченный класс программ, произвольную семантическую эквивалентность оно доказать не может.

## Методы и конкурирующие объяснения

Исходники экспериментов с табличными моделями закреплены в [recipes.py](../../solver/recipes.py). Для основной версии установлен scikit-learn 1.7.2. Значения гиперпараметров и пороги автоматического отбора задавал локальный эксперимент. Ссылки на документацию описывают используемые преобразования.

| Проверка | Источник и значение для эксперимента |
|---|---|
| Q1 | [SplineTransformer](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.SplineTransformer.html). Сопоставили кубические базисы с 8 и 5 узлами при одинаковой линейной части. |
| Q2 | [Duan, 1983. Smearing Estimate](https://www.tandfonline.com/doi/abs/10.1080/01621459.1983.10478017). При обратном переходе от логарифма к исходной шкале вводится поправка по остаткам. Поэтому отдельно проверили её вклад при той же логарифмической модели. |
| Q3, Q4 | [LassoCV](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LassoCV.html), [HuberRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.HuberRegressor.html). Противопоставлены смешанный штраф и отсечение крайних значений обучающей цели соответственно. |
| Q5, Q6 | [GaussianNB](https://scikit-learn.org/1.7/modules/generated/sklearn.naive_bayes.GaussianNB.html), [PolynomialFeatures](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.PolynomialFeatures.html), [LogisticRegression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html). Проверили диагональные дисперсии против регуляризованной QDA, отбор взаимодействий L1 против L2. |
| Q7, Q13 | [Внутреннее перекрёстное кодирование TargetEncoder](https://scikit-learn.org/1.7/auto_examples/preprocessing/plot_target_encoder_cross_val.html), [OneHotEncoder](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.OneHotEncoder.html), [Ridge с LSQR](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html). Важным оказался контроль с полным набором индикаторов, после которого выполнена отдельная проверка на новых данных. |
| Q8–Q10, W1, W2 | [Циклические признаки](https://scikit-learn.org/1.7/auto_examples/applications/plot_cyclical_feature_engineering.html) и [Forecasting, Principles and Practice, гл. 5](https://otexts.com/fpp3/toolbox.html). Измеряли отличие от тренда и сезонного повтора, риск выбора на последнем окне и результат нескольких последовательных внутренних окон. Формула затухания Q9 задана в этом проекте. |

[Восемь прямых контролей](protocols/STRONG.md) · [Проверка полных индикаторов](protocols/CATEGORIES.md) · [Почасовой прогноз](protocols/HOURLY.md) · [Проверка последствий выбора по времени](protocols/WINDOWS.md)

## Неопределённость и контролируемые сравнения

* [Парные перестановочные проверки в SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) и [поправка Холма в statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html). Функции quality.py и независимая сверка перебирают все знаки вектора парных разностей. Условие точности — обменность знаков при нулевой гипотезе. Другую нулевую гипотезу о нулевом среднем при любой асимметрии этот перебор сам по себе не проверяет.
* [GroupKFold](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.GroupKFold.html) иллюстрирует требование разделять группы. [Виды бутстрэпа временных рядов](https://arch.readthedocs.io/en/latest/bootstrap/timeseries-bootstraps.html) различают случайную и фиксированную длину блока. Проект проверяет переданное разбиение и сам реализует парные перевыборки целых групп или круговых блоков в [sampling.py](../../solver/sampling.py). Корректная длина блока зависит от задачи.
* [Руководство pROC](https://cran.r-project.org/web/packages/pROC/refman/pROC.html) предупреждает о вырожденных интервалах для идеальной AUC. [Hoeffding, 1963, раздел 5b](https://userpages.cs.umbc.edu/lomonaco/f08/643/hwk643/Hoeffding.pdf#page=14) даёт представление U-статистики посредством усреднения перестановок. В E8 из него получена собственная консервативная граница разности AUC. Вывод и условия применения приведены в [отчёте](RESULTS.md), проверка чисел — в calibration_audit.py.

## Соревновательные задачи

Все запуски проходили на локальных копиях. Для подвыборок с известными метками использованы собственные разделения. Источники и идентификаторы позволяют понять, что было доступно. Качество обычной отправки организаторам не измерялось.

| Источник | Что действительно получил оценщик |
|---|---|
| [Kaggle Playground S6E9, Predicting Electric Vehicle Purchases](https://www.kaggle.com/competitions/playground-series-s6e9/overview) | Только локальные строки train. [Исходная проверка](protocols/TRANSFER.md), [первый пилот](protocols/EV.md), [второй пилот](protocols/EV2.md), разбиение. Доступ к тестовым меткам Kaggle для эксперимента не требовался. |
| [Kaggle Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer/overview), [Squares in Squares](https://www.kaggle.com/competitions/squares-in-squares/overview) | Поиск среди заданных методов распознавания MNIST и выбор параметров локального конструктора упаковок. |
| [Соревнование Smart Buildings](https://smart-buildings-2026.github.io/competition/index.html), [таблица опубликованных наград](https://github.com/smart-buildings-2026/starter-kit/blob/main/baseline_returns.json) | Выбор управляющих политик по этой таблице. Дополнительная температура воздуха в K из пяти погодных рядов — другая задача прогнозирования, другая метрика и собственные интервалы. Эмулятор во время поиска не запускался. |
| [M4, исходные ряды и оценивание](https://github.com/Mcompetitions/M4-methods) | Поиск на недельных рядах, программы для почасовых рядов и отдельные табличные эксперименты внутри истории. MASE, OWA и RMSE отвечают на разные вопросы. |
| [PACE 2027](https://pacechallenge.org/2027/) | Локальная задача выбора эвристики пути. Итоговая доля покрытия группы графов не является результатом официального тура. |
| [TML-bench](https://github.com/MykolaPinchuk/TML-bench) | Для кривых использованы заранее подготовленные значения и [штатный способ измерения](../../reproduce/scorer/tasks.py). В этих опытах большие модели таблиц заново не обучались. |

Связь с исходными декабрьскими записями зафиксирована в archive-origins.json. Восстановлены только видимые ответы. Использованы серия конфигураций и конкурсные траектории. Для Qwen взяты локальные предложения и программы предыдущего блока. Исходный профиль ответа, управляемое воспроизведение и искусственная ошибка различаются в библиотеке.

## Другие источники

* [Plotly Express, Gapminder](https://plotly.com/python-api-reference/generated/plotly.express.data.html). Две непересекающиеся группы стран, отдельные задания для восстановления пропущенных исторических строк и для невиданных стран. Подготовка.
* [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/), [поставка данных Bokeh](https://docs.bokeh.org/en/3.3.4/docs/reference/sampledata.html), [Travel Mode Choice](https://www.statsmodels.org/stable/datasets/generated/modechoice.html) и [New York City Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). Проверены поставляемые с локальными пакетами подвыборки и агрегаты. Результат по отдельным поездкам относится к имеющимся полям после поездки. Использовать его как прогноз времени прибытия нельзя. [Условия](protocols/EXTERNAL.md).
* Остальные таблицы и календарные ряды получены из локальных комплектов scikit-learn, statsmodels, данных проекта и предыдущего блока. Условия отбора и разбиения описаны в протоколах [переноса](protocols/TRANSFER.md), [внешней проверки](protocols/EXTERNAL.md) и [последовательных окон](protocols/WINDOWS.md). Все опубликованные здесь выводы ограничены конкретными задачами, версиями и разбиениями.
* Для последующей Q13-R использованы [World Bank Fertility Data](https://www.statsmodels.org/stable/datasets/generated/fertility.html) и файл `frbny_nowcast/Nowcasting/data/US/2016-07-29.csv` из локальной [поставки statsmodels 0.14.2](https://pypi.org/project/statsmodels/0.14.2/). Второй файл сверялся по локальному содержимому. Самостоятельная сетевая проверка CSV в репозитории не удалась. Измерения сведены в [таблицу Q13-R](repeated-comparison.csv). Истории M4 для этой панели берутся из того же источника, что у программной проверки, только из разрешённой части ранее не выбранных для таблиц рядов.
