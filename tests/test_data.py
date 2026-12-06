import json
import pytest
from seniorcare_sft.data import encode_example, read_examples, validate_splits


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        if add_generation_prompt:
            return [1, 2, 3]
        return [1, 2, 3, 4, 5]


def test_assistant_only_loss_and_length():
    result = encode_example(FakeTokenizer(), {"prompt": "Hi", "response": "Hello"}, 5)
    assert result["labels"] == [-100, -100, -100, 4, 5]
    with pytest.raises(ValueError, match="exceeding"):
        encode_example(FakeTokenizer(), {"prompt": "Hi", "response": "Hello"}, 4)


def test_validation_errors_and_split_leakage(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"prompt": "", "response": "ok"}))
    with pytest.raises(ValueError, match="non-empty"):
        read_examples(path)
    with pytest.raises(ValueError, match="identical prompts"):
        validate_splits([{"prompt": "Hi"}], [{"prompt": " hi "}])
