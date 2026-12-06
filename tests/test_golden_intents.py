import csv
from collections import Counter
from pathlib import Path


def test_golden_service_area_data():
    with Path("data/intent/golden_test.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == ["TEST_ID", "USER_INPUT", "TARGET_INTENT"]
        rows = list(reader)
    expected = {"HEALTHCARE_ACCESS", "TRANSPORTATION", "MEDICATION_PHARMACY", "HOSPITAL_DISCHARGE", "MEALS_FOOD", "BENEFITS_FINANCIAL", "HOME_SUPPORT_SAFETY", "CAREGIVER_FAMILY", "SOCIAL_WELLBEING", "CASE_STATUS_RISK"}
    assert len(rows) == 500
    assert len({r["TEST_ID"] for r in rows}) == 500
    assert len({r["USER_INPUT"].strip().casefold() for r in rows}) == 500
    counts = Counter(r["TARGET_INTENT"] for r in rows)
    assert set(counts) == expected
    assert all(count == 50 for count in counts.values())
    for file in ("train.csv", "validation.csv"):
        with (Path("data/intent") / file).open(encoding="utf-8", newline="") as source:
            inputs = {r["USER_INPUT"].strip().casefold() for r in csv.DictReader(source)}
        assert not inputs.intersection(r["USER_INPUT"].strip().casefold() for r in rows)
