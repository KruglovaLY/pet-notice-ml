"""Обучение двух версий и оценка на отдельном фиксированном наборе."""
import csv
import hashlib
import json
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LABELS = ['lost', 'found', 'other']


def predict(model, text):
    # Проверяем ввод до обращения к модели; используем это же правило в API позднее.
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        return 'invalid'
    return str(model.predict([text])[0])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    train_path = ROOT / 'data' / 'train.csv'
    eval_path = ROOT / 'eval' / 'cases.jsonl'
    with train_path.open(encoding='utf-8', newline='') as f:
        train = list(csv.DictReader(f))
    cases = [json.loads(line) for line in eval_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    models = {
        'baseline': Pipeline([
            ('features', CountVectorizer()),  # Частоты слов.
            ('classifier', MultinomialNB()),  # Наивный байесовский классификатор.
        ]),
        'candidate': Pipeline([
            ('features', FeatureUnion([
                ('words', TfidfVectorizer(ngram_range=(1, 2))),  # Слова и пары слов.
                ('chars', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))),  # Части слов.
            ])),
            ('classifier', LogisticRegression(random_state=SEED, max_iter=1000)),
        ]),
    }
    out = ROOT / 'artifacts'
    out.mkdir(exist_ok=True)
    for version, model in models.items():
        model.fit([r['text'] for r in train], [r['label'] for r in train])
        predictions = [{**case, 'predicted': predict(model, case['text'])} for case in cases]
        valid = [r for r in predictions if r['expected'] != 'invalid']
        invalid = [r for r in predictions if r['expected'] == 'invalid']
        y = [r['expected'] for r in valid]
        p = [r['predicted'] for r in valid]
        report = {
            'version': version, 'seed': SEED, 'train_sha256': sha256(train_path),
            'eval_sha256': sha256(eval_path), 'valid_cases': len(valid),
            'accuracy': accuracy_score(y, p), 'f1_macro': f1_score(y, p, labels=LABELS, average='macro'),
            'labels': LABELS, 'confusion_matrix': confusion_matrix(y, p, labels=LABELS).tolist(),
            'invalid_cases': len(invalid), 'invalid_passed': sum(r['predicted'] == 'invalid' for r in invalid),
            'errors': [r for r in predictions if r['expected'] != r['predicted']],
            'predictions': predictions,
        }
        (out / f'{version}_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        joblib.dump(model, out / f'{version}.joblib')  # Локальный артефакт; не загружаем недоверенные pickle-файлы.
        print(f'{version}: accuracy={report["accuracy"]:.3f}; F1={report["f1_macro"]:.3f}; invalid={report["invalid_passed"]}/{len(invalid)}')


if __name__ == '__main__':
    main()
