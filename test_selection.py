import contextlib
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch
from local_llm_router import Config, Controller, Blocked, App, make_server, menu, main
import test_router
from sync_openclaw import catalog

class SelectionTests(unittest.TestCase):
    def make(self,tmp):
        base={"context":16384,"base_url":"http://127.0.0.1:1","command":["/not-run"]}
        return Config({"state_dir":tmp,"models":[{**base,"id":"fast","number":1},
            {**base,"id":"power","number":2,"context":65536,"vision":True}],
            "profiles":{"auto":["fast","power"],"auto-power":["power"]},"selected_profile":"auto"})

    def test_persistence_and_menu(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=self.make(tmp);ctl=Controller(cfg)
            with patch.object(ctl,"activate") as load, patch("local_llm_router.read_choice",return_value="a"), patch("builtins.input",return_value="2"):
                menu(cfg,ctl)
                load.assert_called_once_with("power")
            self.assertEqual(Controller(cfg).selected(),"auto-power")
            self.assertEqual(ctl.selection_record.stat().st_mode & 0o777,0o600)
            models,_=catalog(cfg,[])
            self.assertIn("selected",{m["id"] for m in models})

    def test_numbered_auto_and_fixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=Config({**self.make(tmp).raw,"numbered_profiles":{"1":"auto","2":"auto-power"}})
            ctl=Controller(cfg)
            with patch.object(ctl,"activate") as load, patch("local_llm_router.read_choice",return_value="2"):
                menu(cfg,ctl)
                load.assert_called_once_with("power")
                self.assertEqual(ctl.selected(),"auto-power")
            with patch.object(ctl,"activate") as load, patch("local_llm_router.read_choice",return_value="x"), patch("builtins.input",return_value="2"):
                menu(cfg,ctl)
                load.assert_called_once_with("power")
                self.assertEqual(ctl.selected(),"power")
            with self.assertRaises(ValueError):
                cfg.resolve_choice("auto",fixed=True)
            with self.assertRaises(ValueError):
                Config({**cfg.raw,"numbered_profiles":{"1":"auto-power"}})
            path=pathlib.Path(tmp)/"config.json";path.write_text(json.dumps({**cfg.raw,"preload_auto":False}))
            with patch("sys.argv",["llm-router","--config",str(path),"1"]):
                self.assertEqual(main(),0)
            self.assertEqual(Controller(cfg).selected(),"auto")
            with patch.object(Controller,"activate") as load, patch("sys.argv",["llm-router","--config",str(path),"fix","2"]):
                self.assertEqual(main(),0)
                load.assert_called_once_with("power")
            self.assertEqual(Controller(cfg).selected(),"power")

    def test_suspend_resume_failure_and_no_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=self.make(tmp);ctl=Controller(cfg);current=["fast"]
            with patch.object(ctl,"active",side_effect=lambda:current[0]), patch.object(ctl,"activate",side_effect=lambda x:current.__setitem__(0,x)), patch.object(ctl,"unload",side_effect=lambda:current.__setitem__(0,None)), patch.object(ctl,"healthy",return_value=True):
                ctl.choose("auto",preload=False)
                self.assertEqual(ctl.suspend(),{"unloaded":True})
                self.assertEqual(ctl.suspend(),{"unloaded":False})
                self.assertTrue(ctl.pending())
                with self.assertRaises(Blocked): ctl.choose("power")
                current[0]="power"
                with self.assertRaises(Blocked): ctl.resume()
                current[0]=None
                with patch.object(ctl,"activate",side_effect=Blocked("busy")):
                    with self.assertRaises(Blocked): ctl.resume()
                self.assertTrue(ctl.pending())
                self.assertEqual(ctl.resume(),{"restored":True})
                self.assertEqual(ctl.selected(),"auto")
                self.assertEqual(current[0],"fast")
                self.assertFalse(ctl.pending())
                current[0]=None
                ctl.suspend()
                self.assertEqual(ctl.resume(),{"restored":False})
                self.assertIsNone(current[0])

    def test_resume_retries_only_safety_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw=self.make(tmp).raw
            raw["models"][0]["preflight"]=["/check"]
            cfg=Config(raw);ctl=Controller(cfg);current=["fast"]
            with patch.object(ctl,"active",side_effect=lambda:current[0]), patch.object(ctl,"unload",side_effect=lambda:current.__setitem__(0,None)), patch.object(ctl,"activate",side_effect=lambda x:current.__setitem__(0,x)) as activate, patch.object(ctl,"healthy",return_value=True), patch.object(ctl,"command",side_effect=[Blocked("GPU busy"),None]) as check, patch("local_llm_router.time.sleep") as wait:
                ctl.suspend()
                self.assertEqual(ctl.resume(),{"restored":True})
                self.assertEqual(check.call_count,2)
                wait.assert_called_once()
                activate.assert_called_once_with("fast")

    def test_legacy_delegation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp); base=self.make(tmp).raw
            mod=root/"legacy.py"; saved=root/"old.json";lock=root/"old.lock"
            mod.write_text("def managed_model_states():\n return []\ndef loaded_selection():\n return ['ollama']\n");lock.touch()
            cfg=Config({**base,"legacy":{"command":["/legacy"],"module":str(mod),"lock":str(lock),"suspend_record":str(saved)},"models":[{**m,"driver":"process"} for m in base["models"]]})
            ctl=Controller(cfg)
            def legacy_command(args,**kw):
                if args[-1]=="s": saved.write_text("{}")
                else: saved.unlink()
            with patch.object(ctl,"command",side_effect=legacy_command) as cmd:
                self.assertEqual(ctl.suspend(),{"unloaded":True})
                self.assertTrue(ctl.pending())
                self.assertEqual(ctl.resume(),{"restored":True})
                self.assertEqual([c.args[0][-1] for c in cmd.call_args_list],["s","r"])
                self.assertFalse(ctl.pending())

    def test_cli_selection_no_preload(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=self.make(tmp)
            path=pathlib.Path(tmp)/"config.json";path.write_text(json.dumps({**cfg.raw,"preload_auto":False}))
            with patch("sys.argv",["llm","--config",str(path),"auto-power"]):
                self.assertEqual(main(),0)
            self.assertEqual(Controller(cfg).selected(),"auto-power")

class SelectedAPITests(unittest.TestCase):
    setUp = test_router.RouterTests.setUp
    tearDown = test_router.RouterTests.tearDown
    ask = test_router.RouterTests.ask

    def test_selection_api(self):
        self.router.app.config.selected_profile="auto"
        self.ctl.selected=lambda:"auto-from-power"
        self.ctl.selection_generation=lambda:"1"
        self.assertEqual(self.ask("selected")[:2],(200,"power"))
        self.ctl.selected=lambda:"quick"
        self.assertEqual(self.ask("selected")[:2],(200,"quick"))
        self.assertEqual(self.ask("long")[:2],(200,"long"))
        self.ctl.selected=lambda:"auto"
        self.servers[0].mode="oom"
        self.assertEqual(self.ask("selected",headers={"X-LocalLLM-Session":"one"})[:2],(200,"power"))
        self.servers[0].mode="ok"
        self.assertEqual(self.ask("selected",headers={"X-LocalLLM-Session":"one"})[:2],(200,"power"))
        self.ctl.selection_generation=lambda:"2"
        self.assertEqual(self.ask("selected",headers={"X-LocalLLM-Session":"one"})[:2],(200,"quick"))
