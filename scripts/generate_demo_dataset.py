"""Generate a small SYNTHETIC dataset solely to smoke-test the coursework pipeline."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "demo_bug_training.csv"

BUGGY = [
    ("def divide(a, b):\n    return a / b\n", "Division operation has no zero-denominator guard."),
    ("def first_item(items):\n    return items[0]\n", "Empty input causes an index error."),
    ("def get_user(users, key):\n    return users[key]\n", "Missing key can raise KeyError."),
    ("def total(values):\n    result = 0\n    for value in values\n        result += value\n    return result\n", "Missing colon after for statement."),
    ("def append_value(value, values=[]):\n    values.append(value)\n    return values\n", "Mutable default list is shared between calls."),
    ("def parse_value(raw):\n    return eval(raw)\n", "Dynamic evaluation of untrusted input."),
    ("def read_config(path):\n    with open(path) as handle:\n        return handle.read()\n", "File access is not checked for missing file or permissions."),
    ("def ratio(a, b):\n    try:\n        return a / b\n    except:\n        return None\n", "Bare exception handler hides unexpected failures."),
    ("def average(values):\n    return sum(values) / len(values)\n", "Empty values cause division by zero."),
    ("def make_name(user):\n    return user.first + user.last\n", "Missing user attributes may raise AttributeError."),
    ("def get_value(data):\n    return data['value']\n", "Missing dictionary field can raise KeyError."),
    ("def run(command):\n    import subprocess\n    return subprocess.run(command, shell=True)\n", "Shell execution may allow command injection."),
    ("def pop_last(items):\n    return items.pop()\n", "Empty sequence causes IndexError."),
    ("def lookup(name):\n    return user_map[name]\n", "Name user_map is not defined in this function or module."),
    ("def load_json(text):\n    import json\n    return json.loads(text)\n", "Malformed JSON can raise an unhandled decode error."),
    ("def positive(value):\n    if value > 0\n        return True\n    return False\n", "Missing colon after if statement."),
    ("def divide_all(values, divisor):\n    return [v / divisor for v in values]\n", "Zero divisor is not checked."),
    ("def set_status(record):\n    record.status = 'done'\n    return record\n", "None or incompatible record may fail at attribute assignment."),
    ("def get_length(value):\n    return value.length\n", "A string or list uses len rather than a length attribute."),
    ("def save(path, text):\n    f = open(path, 'w')\n    f.write(text)\n", "File handle is not closed with a context manager."),
]

CLEAN = [
    ("def add(a, b):\n    return a + b\n", "Simple addition function."),
    ("def safe_divide(a, b):\n    if b == 0:\n        raise ValueError('b must not be zero')\n    return a / b\n", "Denominator is checked before division."),
    ("def first_or_none(items):\n    return items[0] if items else None\n", "Empty list is handled."),
    ("def get_user(users, key):\n    return users.get(key)\n", "Dictionary lookup uses get."),
    ("def total(values):\n    result = 0\n    for value in values:\n        result += value\n    return result\n", "Loop syntax and accumulation are valid."),
    ("def append_value(value, values=None):\n    if values is None:\n        values = []\n    values.append(value)\n    return values\n", "Mutable collection is created per call."),
    ("def parse_value(raw):\n    import json\n    return json.loads(raw)\n", "Uses a data parser rather than dynamic code execution."),
    ("def read_config(path):\n    from pathlib import Path\n    return Path(path).read_text(encoding='utf-8')\n", "Uses a high-level file read operation."),
    ("def ratio(a, b):\n    try:\n        return a / b\n    except ZeroDivisionError:\n        return None\n", "Handles a specific expected exception."),
    ("def average(values):\n    return sum(values) / len(values) if values else 0\n", "Empty sequence is handled."),
    ("def make_name(user):\n    return f'{user.first} {user.last}'\n", "Formats known user attributes."),
    ("def get_value(data):\n    return data.get('value', 0)\n", "Provides a default dictionary value."),
    ("def pop_last(items):\n    return items.pop() if items else None\n", "Checks the sequence before popping."),
    ("def lookup(name, user_map):\n    return user_map.get(name)\n", "Required mapping is passed into the function."),
    ("def load_json(text):\n    import json\n    try:\n        return json.loads(text)\n    except json.JSONDecodeError:\n        return None\n", "Handles malformed JSON specifically."),
    ("def positive(value):\n    if value > 0:\n        return True\n    return False\n", "Valid conditional syntax."),
    ("def divide_all(values, divisor):\n    if divisor == 0:\n        return []\n    return [v / divisor for v in values]\n", "Checks divisor before list division."),
    ("def set_status(record):\n    if record is None:\n        return False\n    record.status = 'done'\n    return True\n", "Checks record before attribute assignment."),
    ("def get_length(value):\n    return len(value)\n", "Uses built-in len function."),
    ("def save(path, text):\n    with open(path, 'w', encoding='utf-8') as handle:\n        handle.write(text)\n", "Uses a context manager to close the file."),
]

rows = []
for label, samples in ((1, BUGGY), (0, CLEAN)):
    for idx, (source, description) in enumerate(samples, start=1):
        rows.append({
            "issue_id": f"DEMO-{label}-{idx:03d}",
            "description": description,
            "source_code": source,
            "error_log": "Traceback / failing runtime behaviour reported" if label else "",
            "test_results": "Failing reproduction test" if label else "Passing unit test",
            "expected_behavior": "Function returns a valid result for supported inputs.",
            "actual_behavior": "Unexpected exception or unsafe behaviour" if label else "Observed behaviour matches expectation",
            "language": "python",
            "label": label,
        })

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} synthetic demonstration records to {OUT}")
print("This dataset is for demonstrating the pipeline only, not for reporting research-grade model performance.")
