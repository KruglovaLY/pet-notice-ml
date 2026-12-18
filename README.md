# Pet Notice ML

Итоговый проект по дисциплине «Жизненный цикл ML и LLM моделей».

## Постановка задачи

Автоматическая классификация объявлений о домашних животных.
Пользователь — волонтёр, обрабатывающий объявления о потерянных
и найденных собаках.

Классы:
- lost — активный поиск пропавшего животного;
- found — обнаружено животное, осуществляется поиск владельца;
- other — прочие объявления, включая завершённые поиски.

Выбран вариант В — локальная ML-модель. GPU и платные API не нужны.

## Архитектура

Данные → Prepare → Evaluate → Validate → Publish → FastAPI

Airflow управляет последовательностью этапов.
MLflow сохраняет эксперименты, метрики и версии моделей.
Модель выпускается только после прохождения Quality gate.
Docker обеспечивает изолированное выполнение сервиса.
GitHub Actions автоматически запускает проверки.

## Данные и качество

180 синтетических обучающих объявлений, по 60 на класс.
20 независимых проверочных случаев: 18 корректных и 2 невалидных.

| Модель | Accuracy | Macro F1 | Quality gate |
|---|---:|---:|---|
| CountVectorizer + MultinomialNB | 0.722 | 0.693 | FAIL |
| TF-IDF + LogisticRegression | 0.778 | 0.763 | PASS |

Порог Accuracy — 0.75; обработка всех невалидных входов обязательна.
Порог установлен для демонстрации учебного процесса выпуска,
а не для полноценной промышленной эксплуатации.

Данные и eval зафиксированы в Git и имеют SHA-256.
Seed — 42. Кандидат использует словесные n-граммы (1–2)
и символьные n-граммы (3–5), LogisticRegression, max_iter=1000.

## Ограничения

Данные синтетические, сформированы на основе 45 шаблонов.
Результаты не подтверждают качество на реальных объявлениях.
Модель может путать завершённый поиск с активным и пропускать
косвенные формулировки пропажи. Она не идентифицирует
конкретных животных. Вероятности не откалиброваны.

## Установка

Требования: Python 3.11, Git, Docker. GPU не требуется.

```bash
git clone https://github.com/KruglovaLY/pet-notice-ml.git
cd pet-notice-ml

conda create -n pet_ml python=3.11 -y
conda activate pet_ml

python -m pip install -r requirements.txt -r requirements-service.txt -r requirements-test.txt
```

Настройки по умолчанию указаны в .env.example.
При необходимости переменные можно экспортировать в shell.
Файл .env не должен содержаться в Git.

## Обучение и оценка

```bash
python -m pipeline.prepare
python -m pipeline.evaluate
python -m pipeline.validate --version candidate
```

Проверка baseline ожидаемо завершается неуспешным статусом:

```bash
python -m pipeline.validate --version baseline
```

## MLflow и выпуск

В отдельной вкладке терминала из корня проекта:

```bash
conda activate pet_ml
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

UI: http://127.0.0.1:5001

В основной вкладке:

```bash
python -m pipeline.track
python -m pipeline.publish --version candidate
```

Эксперимент: pet-notice-classification.
Модель: pet-notice-classifier.
Рабочий alias: champion.

Файл artifacts/release.json содержит номер версии, run ID,
метрики, путь к модели и SHA-256. Номера Registry при чистом
запуске могут отличаться от номеров в отчёте.

## Airflow

Устанавливается в отдельное виртуальное окружение.

```bash
python -m venv .airflow_venv

.airflow_venv/bin/python -m pip install \
  -r requirements-airflow.txt \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.11.0/constraints-3.11.txt

export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PET_ML_PYTHON="$(python -c 'import sys; print(sys.executable)')"

.airflow_venv/bin/airflow db migrate
.airflow_venv/bin/airflow tasks list pet_notice_ml_pipeline --tree

.airflow_venv/bin/airflow dags test pet_notice_ml_pipeline --conf '{"version":"candidate"}'
.airflow_venv/bin/airflow dags test pet_notice_ml_pipeline --conf '{"version":"baseline"}'
```

Для выполнения DAG должен работать MLflow.
Запуск candidate проходит все 4 этапа.
Запуск baseline останавливается на validate.
Повторное обучение создаёт новые версии в Registry;
при ошибке рабочий релиз остаётся неизменным.
Не следует запускать несколько pipeline одновременно.

## FastAPI

```bash
python -m uvicorn service.app:app --host 127.0.0.1 --port 8000
```

Swagger: http://127.0.0.1:8000/docs

| Метод | Маршрут | Назначение |
|---|---|---|
| GET | /health | Проверка готовности |
| GET | /version | Версия модели |
| POST | /predict | Классификация текста |
| GET | /metrics | Мониторинг |

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Пропала собака, помогите найти"}'
```

Ответ содержит label, confidence, model_version и request_id.
Пустой, слишком длинный или неверного типа ввод возвращает HTTP 422.

## Docker

Сначала необходимо выполнить обучение, регистрацию и publish.

```bash
VER=$(python -c 'import json; print(json.load(open("artifacts/release.json"))["registry_version"])')

docker build -t "pet-notice-ml:release-$VER" .

docker run -d --name pet-notice-demo \
  -p 127.0.0.1:8000:8000 \
  --cpus 1 --memory 512m \
  --cap-drop ALL \
  --security-opt no-new-privileges:true \
  "pet-notice-ml:release-$VER"

curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/version
```

Для освобождения порта остановить контейнер командой
docker stop pet-notice-demo.

## Тесты и CI

```bash
python -m pytest -v
```

16 автоматических тестов проверяют API, классы, невалидный
ввод, мониторинг, целостность модели и Quality gate.

GitHub Actions: .github/workflows/ci.yml.
CI выполняет обучение, проверку качества, тесты, сборку
контейнера и smoke-test без серверов MLflow и Airflow.
Тестовый релиз ci-test не публикуется в Model Registry.

## Rollback

Из Registry выбирается ранее проверенная версия.
В исходной демонстрации выполнен откат с версии 4 на 2
и затем восстановление версии 4.

```bash
python -m pipeline.rollback --version 2
```

После переключения нужно пересобрать образ выбранной версии,
остановить предыдущий контейнер, запустить новый контейнер
и проверить /version и /predict.

Версия, не прошедшая Quality gate, не допускается к откату.

## Мониторинг и безопасность

Мониторинг доступен через /metrics и docker logs.
Фиксируются request_id, версия, статус, latency,
категория прогноза и длина корректного входа.
Текст объявления не записывается в прикладной лог.

Учебные пороги реагирования:
- p95 > 200 мс на выборке от 20 запросов — проверить ресурсы;
- доля HTTP 5xx > 5% на выборке от 20 запросов — диагностика;
- Accuracy < 0.75 на новой размеченной выборке —
  исследование деградации или откат.

HTTP 4xx учитываются отдельно от серверных ошибок.
Истинные классы после выпуска могут собираться путём
ручной разметки новой выборки обезличенных объявлений.

Метрики находятся в памяти и сбрасываются при перезапуске.
Стоимость внешних ML API равна нулю.
Контейнер ограничен одним CPU и 512 МБ памяти.
Лимит текста — 2000 символов по умолчанию.
Проверяется контрольная сумма артефакта, используются
только доверенные локально сформированные модели.
Сервис предназначен для локального учебного запуска,
без публичного доступа и промышленной аутентификации.

## Диагностика

- Несовместимость sklearn: активировать pet_ml и сверить версии.
- Ошибка соединения MLflow: проверить порт 5001 и запуск сервера.
- Airflow: проверить AIRFLOW_HOME и PET_ML_PYTHON.
- Docker daemon недоступен: запустить Docker Desktop.
- HTTP 422: проверить схему и длину текста.
- Docker smoke-test: дождаться ответа /health.

## Подтверждения выполнения

Результаты оценки, релиз, логи Airflow, результаты тестов,
Docker, rollback и мониторинг находятся в evidence/.
Паспорт проекта — project_passport.md.

История CI:
https://github.com/KruglovaLY/pet-notice-ml/actions
