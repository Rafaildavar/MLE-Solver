"""Resuming a bounded budget, factorial cards, and reliable planner receipts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import evidence
from planning import diverse_candidate, factorial_effect, factorial_schedule, grounded_forecast
import progress
from provider import Chat, parse_response, token_usage
import run


def design(profile="direct"):
    return {"kind":"search", "metric":"accuracy", "direction":"max", "default":"a", "search_profile":profile,
            "instruction":"Test the proposed settings.", "max_probes":4, "budget_s":120,
            "candidates":{k:dict(n=n, view=v) for k,n,v in [
                ("a",1,"raw"), ("b",2,"raw"), ("c",1,"other"), ("d",2,"other")]},
            "idea_card":{"research_question":"Does the combination work?", "method":"Change both factors.",
                         "candidate_pair":{"method":"d","control":"a","expected":"better","reason":"Joint effect."},
                         "factorial":{"first":"b","second":"c","first_expected":"better","second_expected":"worse",
                                      "first_reason":"Larger n.","second_reason":"Loss of detail."}}}


def curve():
    return dict(kind="research", candidates=["a","b","c","d"], loss="1 - AUC",
                cheap_levels=[4, 8], target_level=16, max_probes=6)


class ConfigurationTest(unittest.TestCase):
    def test_completed_rectangle_and_direction(self):
        spec = design("hypothesis")
        plan = factorial_schedule(spec, spec["idea_card"]["candidate_pair"])
        self.assertEqual([r["candidate"] for r in plan], ["b","c"])
        self.assertEqual([r["parent"] for r in plan], ["a","a"])
        for goal, sign in [("min",-1),("max",1)]:
            spec["direction"] = goal
            result = factorial_effect(spec, {"a":1.,"b":2.,"c":3.,"d":6.})
            self.assertEqual(result["interaction"],sign*2)
            self.assertEqual(result["joint_gain"],sign*5)
            self.assertEqual(result["first_given_second"],sign*3)
            self.assertEqual(result["second_given_first"],sign*4)

    def test_invalid_rectangles_fail_before_experiment(self):
        for fault in ("budget", "missing", "extra_factor", "bad_anchor", "same", "unknown", "reason"):
            spec = design("robust-hypothesis")
            pair = spec["idea_card"]["candidate_pair"]
            plan = spec["idea_card"]["factorial"]
            if fault == "budget": spec["max_probes"] = 3
            if fault == "missing": pair = None
            if fault == "extra_factor": spec["candidates"]["d"]["z"] = 5
            if fault == "bad_anchor": spec["default"] = "b"
            if fault == "same": plan["second"] = "b"
            if fault == "unknown": plan["first"] = "wrong"
            if fault == "reason": plan["second_reason"] = " "
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                factorial_schedule(spec, pair)

    def test_distances_are_scale_and_order_invariant(self):
        spec = design()
        self.assertEqual(diverse_candidate(spec, {}), "a")
        self.assertEqual(diverse_candidate(spec, {"a":1}), "d")
        next_id = diverse_candidate(spec, {"a":1, "d":2})
        for row in spec["candidates"].values():
            row["n"] *= 1e6
        spec["candidates"] = dict(reversed(list(spec["candidates"].items())))
        self.assertEqual(diverse_candidate(spec, {"d":2,"a":1}), next_id)

    def test_search_uses_existing_slots_and_opt_out(self):
        for enabled, expected in ((True,4),(False,1)):
            spec=design("hypothesis")
            spec.pop("idea_card")
            spec["recover_search"] = enabled
            record = {"trials":[]}
            def observe(work,step,action,rec,deadline):
                value = dict(candidate=action["candidate"], value=float(step))
                rec["trials"].append(dict(action=action,observation=value))
                return value
            with patch.object(run, "observe", side_effect=observe), patch.object(run, "propose", side_effect=RuntimeError):
                _, final, hand = run.configuration_search(None,spec,None,record,time.monotonic()+60)
            self.assertEqual(len({t["action"]["candidate"] for t in record["trials"]}),expected)
            self.assertEqual(hand["probes"],expected)
            self.assertEqual(final["candidate"],record["trials"][-1]["observation"]["candidate"])
            self.assertTrue(all("hypothesis" in t["action"] for t in record["trials"][1:]))

    def test_factorial_no_planner_and_distinct_parent(self):
        spec = design("hypothesis")
        record = {"trials":[]}
        def observe(work,step,action,rec,deadline):
            value = dict(candidate=action["candidate"], value=float(step))
            rec["trials"].append(dict(action=action,observation=value))
            return value
        with patch.object(run, "observe", side_effect=observe), patch.object(run, "propose") as planner:
            _, final, hand = run.configuration_search(None,spec,None,record,time.monotonic()+60)
        planner.assert_not_called()
        self.assertEqual([t["action"]["candidate"] for t in record["trials"]],list("adbc"))
        self.assertEqual(hand["card_comparison"]["gain"],1.)
        self.assertEqual(final["candidate"], "c")
        self.assertEqual(hand["factorial_comparison"]["interaction"],-4.)

    def test_warm_rungs_do_not_reprobe(self):
        for enabled, total in ((True,6),(False,1)):
            spec=curve()
            spec["resume_rungs"] = enabled
            seen = {("b",8)}
            record={"trials":[{"observation":{"candidate":"b","level":8,"loss":.5}}]}
            def observe(work,step,action,rec,deadline):
                name,level = action["candidate"],action["level"]
                self.assertNotIn((name,level),seen)
                self.assertLess(level,spec["target_level"])
                value = dict(candidate=name,level=level,loss={"a":.4,"b":.1,"c":.2,"d":.3}[name])
                rec["trials"].append(dict(action=action,observation=value))
                return value
            with patch.object(run,"observe",side_effect=observe):
                run.rescue_probes(None,spec,record,time.monotonic()+60,seen)
            self.assertEqual(len(seen),total)
            if enabled:
                self.assertIn(("c",8),seen)
                self.assertNotIn(("a",8),seen)

    def test_time_reserve(self):
        with patch.object(run,"observe") as probe:
            run.rescue_probes(None,curve(),{"trials":[]},time.monotonic()+1,set())
            probe.assert_not_called()

    def test_forecast_guard(self):
        observations = {("a",4)}
        for v in (True, -1, 1.1, float("nan"), float("inf"), "0"):
            self.assertFalse(grounded_forecast(curve(),observations,"a",v))
        self.assertFalse(grounded_forecast(curve(),observations,"b",.1))
        self.assertTrue(grounded_forecast(curve(),set(),"b",.1))
        self.assertTrue(grounded_forecast(dict(curve(),loss="RMSE"),observations,"a",4.))
        self.assertFalse(grounded_forecast(dict(curve(),loss="classification error (1 - accuracy)"),
                                           observations,"a",1.01))


class ReceiptsTest(unittest.TestCase):
    def test_no_ambiguous_numbers_or_duplicate_keys(self):
        huge = '{"x":' + "9" * 400 + '}'
        for raw in ('[]','{"x":{"a":1,"a":2}}','{"x":1e9999}','{"x":Infinity}','{"x":NaN}',huge):
            with self.assertRaises(ValueError):
                parse_response(raw)

    def test_reject_duplicate_keys_in_envelope(self):
        chat=Chat("test","http://localhost:1",None,"adapter")
        with patch("provider.subprocess.run",return_value=Mock(returncode=0,stdout=b'{"choices":[], "choices":[]}')):
            with self.assertRaisesRegex(ValueError,"Duplicate key"):
                chat.ask([],time.monotonic()+10)

    def test_usage_distinguishes_zero_unknown_and_partial(self):
        data = token_usage([dict(prompt_tokens=0,completion_tokens=12,reasoning_tokens=True),
                            dict(prompt_tokens=None,completion_tokens=0)],3)
        self.assertEqual(data["prompt_tokens"],dict(known_requests=1,missing_requests=2,known_sum=0))
        self.assertEqual(data["completion_tokens"]["known_sum"],12)
        self.assertIsNone(data["reasoning_tokens"]["known_sum"])

    def test_text_parts_and_missing_counts(self):
        body = {"choices":[{"message":{"content":[{"type":"text","text":'{"x":'},{"type":"text","text":"1}"}]}}],
                "usage":[42]}
        chat=Chat("test","http://localhost:1",None,"adapter")
        with patch("provider.subprocess.run",return_value=Mock(returncode=0,stdout=json.dumps(body).encode())):
            self.assertEqual(chat.ask([],time.monotonic()+10),{"x":1})
        self.assertIsNone(chat.calls[0]["completion_tokens"])

    def test_truncated_result_is_journaled_not_selected(self):
        body = {"choices":[{"message":{"content":'{"x":1}'},"finish_reason":"length"}],"usage":{"prompt_tokens":0}}
        with TemporaryDirectory() as tmp:
            trace=Path(tmp)/"calls"
            chat=Chat("test","http://localhost:1",None,"adapter",trace_dir=trace)
            with patch("provider.subprocess.run",return_value=Mock(returncode=0,stdout=json.dumps(body).encode())):
                with self.assertRaisesRegex(ValueError,"Incomplete"):
                    chat.ask([],time.monotonic()+10)
            r=evidence.read(trace/"0001.result.json")
            self.assertEqual(r["status"],"error")
            self.assertEqual(r["metadata"]["prompt_tokens"],0)
            self.assertEqual(r["content"],'{"x":1}')

    def test_checkpoint_never_invents_zero(self):
        spec=design()
        t=dict(action={"candidate":"a"}, observation={"candidate":"a","value":.4})
        record=dict(model="x",trials=[t])
        partial=progress.make(spec,record)["card_comparison"]
        self.assertEqual(partial["missing"],["method"])
        self.assertNotIn("gain",partial)
        record["trials"].append(dict(action={"candidate":"d"},observation={"candidate":"d","value":.25}))
        self.assertLess(progress.make(spec,record)["card_comparison"]["gain"],0)

    def test_checkpoint_detects_changed_observation_or_published_run(self):
        with TemporaryDirectory() as tmp:
            work=Path(tmp)
            spec=design()
            record=dict(model="x",trials=[dict(action={"candidate":"a"},observation={"candidate":"a","value":.6})])
            run.save(work/"task.json",spec)
            for k,v in record["trials"][0].items():
                run.save(work/(k+"-1.json"),v)
            progress.checkpoint(work,spec,record)
            self.assertEqual(progress.inspect(work)["status"],"checkpoint")
            run.save(work/"observation-1.json",{})
            with self.assertRaisesRegex(ValueError,"observed"):
                progress.inspect(work)
            run.save(work/"handoff.json",{})
            with self.assertRaisesRegex(ValueError,"published"):
                progress.inspect(work)
