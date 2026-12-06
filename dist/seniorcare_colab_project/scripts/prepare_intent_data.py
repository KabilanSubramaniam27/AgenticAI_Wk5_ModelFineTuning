"""Split the authored 500-example dataset by its documented subject blocks."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

SOURCE = Path('data/intent/golden_test.csv')
DEST = Path('data/intent/area_sft')


def main():
    groups = defaultdict(list)
    with SOURCE.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            groups[row['TARGET_INTENT']].append(row)
    result = {'train': [], 'validation': [], 'test': []}
    rng = random.Random(42)
    for label, rows in sorted(groups.items()):
        if len(rows) != 50:
            raise ValueError(f'{label}: expected five consecutive subject blocks of 10 examples')
        ids = [int(row['TEST_ID'].split('_')[1]) for row in rows]
        if ids != list(range(ids[0], ids[0] + 50)) or (ids[0] - 1) % 50:
            raise ValueError(f'{label}: expected original contiguous ordered test IDs')
        blocks = [rows[i:i + 10] for i in range(0, 50, 10)]
        rng.shuffle(blocks)
        for split, indices in [('train', (0, 1, 2)), ('validation', (3,)), ('test', (4,))]:
            result[split].extend(row for i in indices for row in blocks[i])
    DEST.mkdir(parents=True, exist_ok=True)
    for split, rows in result.items():
        with (DEST / f'{split}.jsonl').open('w', encoding='utf-8') as output:
            for row in rows:
                output.write(json.dumps({'id': row['TEST_ID'], 'prompt': row['USER_INPUT'], 'response': row['TARGET_INTENT']}, ensure_ascii=False) + '\n')
        print(f'{split}: {len(rows)}')


if __name__ == '__main__':
    main()
