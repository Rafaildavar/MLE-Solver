"""Static program tools must preserve the declared experiment and reject ambiguous edits."""
import ast
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from program_tools import equivalent, planned_variants, repair_shapes, statement_control

module = importlib.util.spec_from_file_location("v5_programs", Path(__file__).with_name("code_research.py"))
code = importlib.util.module_from_spec(module)
module.loader.exec_module(code)

PHASE = """def solve(train, query):
    x = np.asarray(train, dtype=float)
    p = query['period']
    levels = np.full(p, 0.0)
    levels = np.mean(x[:p])
    for i in range(len(x)):
        levels[i % p] = 0.3*x[i] + 0.7*levels[i % p]
    return [levels[(len(x)+i) % p] for i in range(query['horizon'])]
"""
SMOOTH = """def solve(train, query):
    x = np.asarray(train, dtype=float)
    n = len(x)
    w = 2 * query['period']
    half = w // 2
    padded = np.pad(x, (half, half), mode='edge')
    kernel = np.ones(w) / w
    trend = np.convolve(padded, kernel, mode='valid')[half:half+n]
    diff = x - trend
    return (diff + trend[-1]).tolist()
"""
METHOD = """def solve(train, query):
    # alpha = 1.0
    alpha = (
        1.0
    )
    out = train[-1] * alpha
    return [out] * query['horizon']
"""
PLAN = dict(values=[.25, .75], name="alpha", expected="better", hypothesis="Test shrinkage.")
CONTRACT = {"shape_contract": {"broadcast_mean": True, "padded_trend": "left"}}
INTERFACE = {"numpy": ["full","mean","asarray","pad","ones","convolve"]}


class Changes(unittest.TestCase):
    def test_equivalent_ignores_only_doc_and_format(self):
        changed = METHOD.replace("# alpha = 1.0", '"The documented method."')
        self.assertTrue(equivalent(METHOD, changed))
        self.assertFalse(equivalent(METHOD, changed.replace("1.0", "0.5")))
        self.assertFalse(equivalent(METHOD, None))
        self.assertFalse(equivalent("a =","a ="))

    def test_full_statement_sequence(self):
        edits = [dict(function="solve", old="alpha=1.0\nout=train[-1]*alpha",
                      new="alpha = .2\nout = train[-1] * alpha")]
        result = statement_control(METHOD, edits)
        self.assertIn("    # alpha = 1.0\n    alpha = .2\n    out =", result)
        ast.parse(result)
        planned, reason = code.prepare_card_control(
            dict(source=METHOD, paired_control=dict(statements=edits, hypothesis="Fixed", expected="worse")), 1, 1, {})
        self.assertIsNone(reason)
        self.assertEqual(planned["source"], result)

    def test_two_blocks_and_quoted_literals_never_count(self):
        edit = [dict(function="solve", old="a=1", new="a=2")]
        samples = ["def solve():\n    a=1\n    a=1", "def solve():\n    'a=1'",
                   "def solve():\n    a=1 # other", "def solve():\n    a=1; b=4",
                   "def solve():\n    def f():\n        a=1", "def solve():\n    pass"]
        for source in samples:
            with self.subTest(source=source), self.assertRaises(ValueError):
                statement_control(source, edit)

    def test_control_plan_cannot_mix_source_and_statements(self):
        action = {"source": METHOD, "paired_control": dict(source=PHASE, hypothesis="x", expected="worse",
                                                            statements=[{"old":"a=1","new":"a=2"}])}
        self.assertEqual(code.prepare_card_control(action, 1, 1, {}), (None,"invalid_control_plan"))

    def test_multi_edit_uses_prior_result(self):
        edits = [dict(function="solve",old="alpha=1.0", new="alpha = .1"),
                 dict(function="solve",old="alpha=.1", new="alpha = .2")]
        self.assertIn("alpha = .2", statement_control(METHOD, edits))

    def test_sweep_has_declared_order_and_parent(self):
        proposals = planned_variants(PLAN, METHOD, 2, 2)
        self.assertEqual(len(proposals), 2)
        for v,p in zip(PLAN["values"], proposals):
            self.assertEqual(p["parent"], 2)
            self.assertEqual(p["kind"], "revision")
            self.assertEqual(p["source"], METHOD.replace("        1.0", "        "+str(v)))
            self.assertEqual(p["expected"], "better")

    def test_utf8_positions(self):
        source = "def solve(train, query):\n    смысл = 1.0\n    return смысл\n"
        v = planned_variants(dict(PLAN,name="смысл"), source, 1, 2)
        self.assertEqual(v[0]["source"], source.replace("1.0","0.25"))

    def test_ambiguous_or_forbidden_sweeps(self):
        for replacement in ["alpha = train[0]", "alpha = True", "alpha = x = 1", "alpha = 1e500",
                            "alpha = 1\n    alpha += .1", "for alpha in train:\n        pass"]:
            with self.subTest(text=replacement), self.assertRaises(ValueError):
                planned_variants(PLAN,"def solve(train, query):\n    "+replacement+"\n",1,2)
        for change in (dict(values=[True]), dict(values=[1.]), dict(values=[]), dict(values=[.1,.1]),
                       dict(values=[float("nan")]), dict(name="train"), dict(other="x"), dict(hypothesis=" ")):
            with self.assertRaises(ValueError):
                planned_variants(dict(PLAN,**change), METHOD, 1, 2)
        with self.assertRaises(ValueError):
            planned_variants(PLAN,METHOD,1,1)

    def test_contract_and_interface_both_required(self):
        for source in (PHASE, SMOOTH):
            for card, interface in [(None, INTERFACE), ({}, INTERFACE), (CONTRACT, {}),
                                    ({"shape_contract":{"broadcast_mean":1,"padded_trend":"right"}}, INTERFACE)]:
                self.assertEqual(repair_shapes(source,card,interface),(source,[]))

    def test_shape_ambiguity_and_shadowed_helpers(self):
        for source in (PHASE.replace("p = query", "np = query\n    p = query"),
                       PHASE.replace("x[:p]", "x[-p:]"), PHASE.replace("x[:p]", "x[:p], axis=0"),
                       PHASE.replace("0.0)", "0)"), PHASE.replace("    return", "    levels = 1\n    return"),
                       SMOOTH.replace("2 *", "3 *"), SMOOTH.replace("mode='edge'", "mode='wrap'"),
                       SMOOTH.replace("half:half+n", "half:half+n:2"), "def solve(:"):
            with self.subTest(source=source):
                self.assertEqual(repair_shapes(source, CONTRACT, INTERFACE), (source,[]))

    def test_exact_authorized_repair_and_idempotence(self):
        for source, old, new, marker in ((PHASE,"levels = np.mean","levels[:] = np.mean","broadcast_mean"),
                                         (SMOOTH,"[half:half+n]","[:n]","padded_trend")):
            fixed, changes = repair_shapes(source, CONTRACT, INTERFACE)
            self.assertEqual(fixed, source.replace(old,new))
            self.assertEqual(changes,[marker])
            self.assertEqual(repair_shapes(fixed,CONTRACT,INTERFACE),(fixed,[]))

    def test_numerical_contract_on_short_histories(self):
        # Only the two constant fixtures in this file, never generated programs or a model response.
        for n in (1, 3, 5, 20):
            x = np.arange(n,dtype=float)
            query = {"period":3,"horizon":7}
            levels = np.full(3,np.mean(x[:3]))
            for i,a in enumerate(x):
                levels[i % 3] = .3*a + .7*levels[i % 3]
            target = [levels[(n+i)%3] for i in range(7)]
            trend = np.array([np.mean([x[min(n-1,max(0,i+j))] for j in range(-3,3)]) for i in range(n)])
            for source, expected in ((PHASE,target),(SMOOTH,x-trend+trend[-1])):
                env = {"np":np, "__builtins__":{"float":float,"range":range,"len":len}}
                fixed,_ = repair_shapes(source, CONTRACT, INTERFACE)
                exec(fixed,env)
                np.testing.assert_allclose(env["solve"](x,query),expected,atol=1e-12)

    def test_no_gain_on_partial_pair_and_real_tie(self):
        spec = dict(metric="OWA",direction="min")
        rows = [dict(index=1, score=.45),dict(index=2,error="broken")]
        partial = code.card_ablation_result(spec,rows,1,2,None)
        self.assertEqual(partial["reason"],"control_failed")
        self.assertNotIn("gain",partial)
        rows[1] = dict(index=2,score=.45)
        self.assertEqual(code.card_ablation_result(spec,rows,1,2,None)["outcome"],"tie")
