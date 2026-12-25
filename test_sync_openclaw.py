import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from local_llm_router import Config, Controller, Blocked
from sync_openclaw import synchronize, atomic_update


def fixture():
    common = {"base_url": "http://127.0.0.1:1", "command": ["/not-run"],
              "context": 262144, "vision": True, "tools": True}
    cfg = Config({"models":[
        {**common, "id":"muse", "name":"Muse text", "number":1, "purpose":"Fast", "vision":False},
        {**common, "id":"qwen4", "name":"Qwen4", "number":2, "aliases":["llm-1"]},
        {**common, "id":"long", "name":"Long", "number":3, "context":1048576},
        {**common, "id":"older", "name":"Old model"}],
        "profiles":{"auto":["muse","qwen4","long"],"auto-from-power":["qwen4","long"]},
        "current_profile":"qwen4"})
    data = {
        "models":{"providers":{"tabby":{"baseUrl":"http://bridge/v1","apiKey":"KEEP", "models":[
            {"id":"llm-1","name":"Qwen previous","contextWindow":1,"maxTokens":4096,"custom":"keep"},
            {"id":"stale","name":"Old removed"}, {"id":"current","maxTokens":1024}]},
            "other":{"apiKey":"OTHER","models":[{"id":"untouched"}]}}},
        "agents":{"defaults":{"models":{},"model":{"primary":"other/old","fallbacks":["other/backup"]}},
            "entries":{"local":{"model":{"primary":"tabby/llm-1","fallbacks":["other/backup"]},
                "utilityModel":"other/u","models":{"tabby/llm-1":{"alias":"local-1","custom":1},
                    "tabby/stale":{"alias":"local-2"},"other/untouched":{"alias":"keep"}},
                "instructions":"unchanged"},"remote":{"model":{"primary":"other/x"}}}},
        "secrets":{"secret":"do not touch"}
    }
    return cfg,data


class SyncTests(unittest.TestCase):
    def test_scope_and_renumbering(self):
        cfg, old = fixture()
        original = json.dumps(old)
        new,count,chosen = synchronize(cfg,old,"tabby",["local"],False,"auto","current")
        self.assertEqual(json.dumps(old), original)
        self.assertEqual(chosen,1)
        self.assertEqual(count,8)
        self.assertEqual(new["models"]["providers"]["tabby"]["apiKey"],"KEEP")
        self.assertEqual(new["models"]["providers"]["other"],old["models"]["providers"]["other"])
        self.assertEqual(new["secrets"],old["secrets"])
        self.assertEqual(new["agents"]["defaults"],old["agents"]["defaults"])
        self.assertEqual(new["agents"]["entries"]["remote"],old["agents"]["entries"]["remote"])
        catalog={m["id"]:m for m in new["models"]["providers"]["tabby"]["models"]}
        self.assertEqual(catalog["muse"]["name"],"1 · Fast · Muse text")
        self.assertEqual(catalog["muse"]["input"],["text"])
        self.assertEqual(catalog["llm-1"]["custom"],"keep")
        self.assertEqual(catalog["llm-1"]["maxTokens"],4096)
        self.assertEqual(catalog["auto"]["contextWindow"],1048576)
        self.assertNotIn("stale",catalog)
        agent=new["agents"]["entries"]["local"]
        self.assertEqual(agent["model"],{"primary":"tabby/auto","fallbacks":["other/backup"]})
        self.assertEqual(agent["utilityModel"],"tabby/current")
        self.assertEqual(agent["models"]["tabby/muse"]["alias"],"local-1")
        self.assertEqual(agent["models"]["tabby/qwen4"]["alias"],"local-2")
        self.assertEqual(agent["models"]["tabby/llm-1"]["alias"],"local-llm-1")
        self.assertEqual(agent["models"]["tabby/llm-1"]["custom"],1)
        self.assertEqual(agent["models"]["tabby/auto"]["alias"],"auto")
        self.assertNotIn("tabby/stale",agent["models"])
        self.assertEqual(agent["models"]["other/untouched"],{"alias":"keep"})

    def test_defaults_and_keep_extra(self):
        cfg,old=fixture()
        new,count,chosen=synchronize(cfg,old,"tabby",defaults=True,keep_extra=True)
        self.assertEqual(count,9)
        self.assertEqual(chosen,1)
        self.assertEqual(new["agents"]["defaults"]["model"],old["agents"]["defaults"]["model"])
        self.assertEqual(new["agents"]["entries"],old["agents"]["entries"])
        self.assertTrue(any(m["id"]=="stale" for m in new["models"]["providers"]["tabby"]["models"]))

    def test_refuse_wrong_selection(self):
        cfg,old=fixture()
        for args in (("missing",["local"]),("tabby",["missing"]),("tabby",[])):
            with self.assertRaises(ValueError):
                synchronize(cfg,old,*args)
        with self.assertRaises(ValueError):
            synchronize(cfg,old,"tabby",["local"],primary="wrong")

    def test_atomic_private_backup_and_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/"config.json"
            path.write_text('{"secret":"old"}')
            old=path.read_bytes()
            backup=atomic_update(path,old,{"secret":"new"})
            self.assertEqual(backup.read_bytes(),old)
            self.assertEqual(backup.stat().st_mode&0o777,0o600)
            self.assertEqual(backup.parent.stat().st_mode&0o777,0o700)
            self.assertEqual(path.stat().st_mode&0o777,0o600)
            self.assertEqual(json.loads(path.read_text()),{"secret":"new"})
            with self.assertRaises(ValueError):
                atomic_update(path,old,{"secret":"wrong"})
            self.assertEqual(json.loads(path.read_text()),{"secret":"new"})


class TransitionTests(unittest.TestCase):
    def test_settle_before_legacy_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);mod=root/"legacy.py"; lock=root/"lock"
            mod.write_text("def managed_model_states():\n return []\n");lock.touch()
            cfg=Config({"state_dir":str(root/"state"),"settle_after_unload":5,
                "legacy":{"command":["/not-run"],"module":str(mod),"lock":str(lock)},
                "models":[{"id":"host","driver":"legacy","legacy_model":"host","context":4096,
                    "base_url":"http://127.0.0.1:1","post_unload_preflight":["/check"]}]})
            ctl=Controller(cfg)
            events=[]
            with patch.object(ctl,"active",side_effect=[None,"host"]), \
                 patch.object(ctl,"process_state",return_value={"model":"native"}), \
                 patch.object(ctl,"unload",side_effect=lambda:events.append("unload")), \
                 patch("local_llm_router.time.sleep",side_effect=lambda n:events.append(n)), \
                 patch.object(ctl,"command",side_effect=lambda args,**kw:events.append(args[0])), \
                 patch.object(ctl,"healthy",return_value=True):
                ctl.activate("host")
            self.assertEqual(events,["unload",5.0,"/check","/not-run"])


if __name__=="__main__":
    unittest.main()
