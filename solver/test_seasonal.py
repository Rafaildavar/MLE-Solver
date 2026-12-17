"""An explicit seasonal contract authorizes only the declared lag read."""
import importlib.util
from pathlib import Path
import unittest

module = importlib.util.spec_from_file_location("solver_programs", Path(__file__).with_name("code_research.py"))
code = importlib.util.module_from_spec(module)
module.loader.exec_module(code)

CARD = {"seasonal_lag": "repeat_last_period"}
PROGRAM = """def solve(history, config):
    p = config["period"]
    stop = config["horizon"]
    count = len(history)
    if count < p:
        return [history[-1]] * stop
    output = []
    for j in range(stop):
        k = count - p + j  # не трогать текст
        if k >= 0:
            output.append(history[k])
    return output
"""


class SeasonalContract(unittest.TestCase):
    def test_one_step_changes_and_is_idempotent(self):
        corrected = PROGRAM.replace("count - p + j", "count - p + (j % p)")
        self.assertEqual(code.repeat_last_period(PROGRAM, CARD), corrected)
        self.assertEqual(code.repeat_last_period(corrected, CARD), corrected)

    def test_required_contract_and_provenance(self):
        for card in (None, {}, {"seasonal_lag": "unrestricted"}):
            self.assertEqual(code.repeat_last_period(PROGRAM, card), PROGRAM)
        for before, after in (("range(stop)", "range(1, stop)"), ("count < p", "count < 3"),
                              ("len(history)", "len(output)"), ("history[k]", "output[k]"),
                              ("count - p + j", "count - p + j - 1"), ("k >= 0", "k < count"),
                              ("history[k]", "history[k] + k"), ("count - p", "count - 2 * p"),
                              ("k = count", "p = 7\n        k = count"), ('"period"', '"window"')):
            source = PROGRAM.replace(before, after)
            self.assertEqual(code.repeat_last_period(source, CARD), source)
        self.assertEqual(code.repeat_last_period("def ?", CARD), "def ?")

