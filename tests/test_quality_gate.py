from pipeline.validate import gate


def test_gate_pass():
    assert gate({
        "accuracy": 0.778,
        "invalid_cases": 2,
        "invalid_passed": 2
    })


def test_gate_low_accuracy():
    assert not gate({
        "accuracy": 0.722,
        "invalid_cases": 2,
        "invalid_passed": 2
    })


def test_gate_invalid_input():
    assert not gate({
        "accuracy": 0.9,
        "invalid_cases": 2,
        "invalid_passed": 1
    })
