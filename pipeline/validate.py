"""Quality gate: порог зафиксирован заранее, не подбирается по eval."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_ACCURACY = 0.75


def gate(report):
    return report['accuracy'] >= MIN_ACCURACY and report['invalid_cases'] > 0 and report['invalid_passed'] == report['invalid_cases']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=['baseline', 'candidate'], default='candidate')
    args = parser.parse_args()
    report = json.loads((ROOT / 'artifacts' / f'{args.version}_report.json').read_text(encoding='utf-8'))
    passed = gate(report)
    print(f'Quality gate: {"PASS" if passed else "FAIL"}; accuracy={report["accuracy"]:.3f}; порог={MIN_ACCURACY}')
    raise SystemExit(0 if passed else 1)  # Код 1 блокирует дальнейший выпуск.


if __name__ == '__main__':
    main()
