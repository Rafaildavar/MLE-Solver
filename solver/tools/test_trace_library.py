"""Development-only extraction, provenance, contamination and time filters."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import trace_library as library
from trace_library import evidence
from provider import token_usage


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False))
    return evidence.sha(path)


class DevelopmentArchive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "sources.json"
        self.output = self.root / "corpus.jsonl"
        self.a = self.source("first", "digits", 1, "2026-10-01T00:00:00Z")
        self.b = self.source("second", "housing", 2, "2026-10-05T00:00:00Z")

    def source(self, name, family, i, stamp):
        w = self.root / name
        w.mkdir()
        secret = "private-canary"
        configs = {secret:dict(learner="knn3", view="pixels", comment=secret, arbitrary=4,
                               unknown={"text":secret},cold=secret)}
        spec = dict(kind="search", metric="accuracy", seed=1, direction="max", default=secret,
                    candidates=configs, max_probes=4, search_profile="direct", instruction=secret)
        value = .4+.1*i
        hand = dict(task_kind="search",selected=secret,config=configs[secret],development_score=value,probes=1,
                    model=secret, trace="solver_record.json",evidence="evidence.json",planner_usage=token_usage([],0))
        act = dict(action="probe",candidate=secret)
        obs = dict(candidate=secret,value=value, diagnostics=dict(note=secret))
        filenames = ("run.py","tabular.py","provider.py","evidence.py","recipes.py","planning.py","sampling.py",
                     "validation.py","progress.py")
        rec = dict(model=secret, status="ok",calls=[],trials=[dict(action=act,observation=obs)],elapsed_s=.5,
                   source_sha256={k:evidence.sha(evidence.HERE/k) for k in filenames},planner_usage=token_usage([],0))
        for filename, obj in [("task.json",spec),("handoff.json",hand),("solver_record.json",rec),
                              ("action-1.json",act),("observation-1.json",obs),("action-2.json",dict(action="finish",candidate=secret))]:
            save(w/filename,obj)
        digest = save(w/"evidence.json", evidence.prepare(w,spec,rec,hand,2,w/"action-2.json"))
        save(w/"scorer_output.json",{"holdout":"NEVER_EXPORT_ME"})
        return dict(workspace=name,expected=digest,family=family,available_at=stamp,origin="controlled")

    def build(self, entries):
        sha = save(self.manifest,entries)
        return library.build(self.manifest,sha,self.output)

    def test_strict_whitelist_and_deduplication(self):
        r = self.build([self.a,self.a,self.b])
        self.assertEqual((r["read"],r["unique"]),(3,2))
        text = self.output.read_text()
        for word in ("private-canary","NEVER_EXPORT_ME","holdout","diagnostics","comment","unknown","arbitrary","workspace","raw"):
            self.assertNotIn(word,text)
        for row in map(json.loads,text.splitlines()):
            self.assertEqual(row["selected"],0)
            self.assertEqual(row["steps"][0]["config"],{"learner":"knn3","view":"pixels"})

    def test_strict_before_exclusion_and_origin(self):
        sha = self.build([self.a,self.b])["sha256"]
        self.assertEqual(library.select(self.output,sha,before=self.b["available_at"],exclude=["digits"]),[])
        rows = library.select(self.output,sha,before="2026-10-10T00:00:00Z",exclude=["housing"])
        self.assertEqual([r["family"] for r in rows],["digits"])
        self.assertEqual(library.select(self.output,sha,before="2026-10-10T00:00:00Z",exclude=["housing"],origin="live"),[])
        with self.assertRaises(ValueError):
            library.select(self.output,sha,before=self.b["available_at"],exclude=[])

    def test_modified_workspace_or_missing_external_digest(self):
        with self.assertRaises(ValueError):
            self.build([dict(self.a,expected=None)])
        save(self.root/self.a["workspace"]/"solver_record.json",{})
        with self.assertRaises(ValueError):
            self.build([self.b,self.a])
        self.assertFalse(self.output.exists())

    def test_conflicting_or_malformed_provenance(self):
        with self.assertRaises(ValueError):
            self.build([self.a,dict(self.a,family="other")])
        for bad in (dict(origin="unknown"),dict(available_at="2030-01-01"),dict(family="first/answer")):
            with self.assertRaises(ValueError):
                self.build([dict(self.a,**bad)])
        with self.assertRaises(ValueError):
            library.build(self.manifest,"1"*64,self.output)

    def test_no_overwrite_and_independent_digest_on_query(self):
        sha=self.build([self.a])["sha256"]
        with self.assertRaises(FileExistsError):
            self.build([self.a])
        self.output.write_text("")
        with self.assertRaises(ValueError):
            library.select(self.output,sha,before=self.b["available_at"],exclude=["housing"])

    def test_duplicate_identity_across_replays_keeps_earlier_time(self):
        c = self.source("copy","digits",1,"2026-10-04T00:00:00Z")
        w=self.root/"copy"
        record=evidence.read(w/"solver_record.json")
        record["elapsed_s"]=1.3
        lock=evidence.read(w/"evidence.json")
        lock["files"]["solver_record.json"]=save(w/"solver_record.json",record)
        c["expected"]=save(w/"evidence.json",lock)
        result=self.build([c,self.a])
        self.assertEqual(result["unique"],1)
        self.assertEqual(evidence.read(self.output)["available_at"],self.a["available_at"])
