import json
import os
import pty
import select
import subprocess
import sys
import pathlib
import tempfile
import time
import unittest
from unittest.mock import patch

from router_monitor import Telemetry, ResponseMetrics, snapshot, render, read_state
from local_llm_router import Controller, Blocked, App, make_server, live_frame, refresh_interval
import test_router
import test_selection


class MonitorTests(unittest.TestCase):
    def test_usage_privacy_and_bounded_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            stats = Telemetry(root)
            stats.start({"requested":"auto","estimated_input":20,"images":1,"tools":False})
            m = ResponseMetrics(stats, streaming=True)
            m.line(b'data: {"choices":[{"delta":{"content":"SENSITIVE_TEST_TEXT"}}]}')
            m.observe({"usage":{"prompt_tokens":31,"completion_tokens":6,
                      "prompt_tokens_details":{"cached_tokens":13}},
                       "timings":{"prompt_per_second":50,"predicted_per_second":15}})
            m.publish(force=True)
            stats.finish("completed")
            for i in range(80):
                stats.event("switch","fast","slow","context")
            d = read_state(stats.path)
            self.assertEqual(d["count"],1)
            self.assertEqual(d["request"]["input"],31)
            self.assertEqual(d["request"]["cached_tokens"],13)
            self.assertEqual(d["request"]["tg"],15)
            self.assertEqual(len(d["events"]),60)
            self.assertNotIn("SENSITIVE_TEST_TEXT",stats.path.read_text())
            self.assertEqual(stats.path.stat().st_mode & 0o777,0o600)
            self.assertEqual(d["outcomes"],{"completed":1})

    def test_muse_numeric_log_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            stats = Telemetry(root)
            stats.start({"requested":"auto","estimated_input":20})
            log = root/"backend.log"
            log.write_text("old prompt content")
            m = ResponseMetrics(stats)
            m.mark_log(log)
            with log.open("a") as f:
                f.write("\nllm_turn_stats session_id=secret reason=x prompt_tokens=45 reused_prompt_tokens=20 prefilled_prompt_tokens=25 completion_tokens=3 prefill_ms=1.0 prefill_tok_s=25.0 decode_ms=4.0 decode_tok_s=7.5 total_ms=5.0 finish=stop\n")
            m.log_stats()
            m.publish(force=True)
            d=read_state(stats.path)["request"]
            self.assertEqual((d["input"],d["cached_tokens"],d["pp"],d["tg"]),(45,20,25,7.5))
            self.assertNotIn("secret",stats.path.read_text())
            self.assertNotIn("ttft",d)

    def test_muse_timing_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats=Telemetry(pathlib.Path(tmp))
            stats.start({"requested":"auto","estimated_input":20})
            m=ResponseMetrics(stats)
            m.muse_headers('{"ttft_ms":250,"prefill_tok_s":213,"decode_tok_s":97}')
            m.publish(force=True)
            d=read_state(stats.path)["request"]
            self.assertEqual((d["ttft"],d["pp"],d["tg"]),(.25,213,97))

    def test_frame_stays_fixed_when_metrics_and_events_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=test_selection.SelectionTests.make(self,tmp)
            state=snapshot(cfg,Controller(cfg),hardware=False)
            before=live_frame(cfg,state,100,24,5).splitlines()
            state["request"]={"count":1,"state":"completed","model":"quick","input":876,
                "output":127,"cached_tokens":41,"observed_pp":4939.6,"observed_tg":152.7,
                "ttft":.2,"context":131072,"output_budget":1264}
            state["events"]=[{"time":0,"action":"retry","old":"quick","reason":"x"*200}]*5
            state["gpu"]=[["GPU","0","22143","24564"]]
            state["ram"]=(9122611,31142707)
            state["cache"]={"prefix_entries":1}
            after=live_frame(cfg,state,100,24,5).splitlines()
            self.assertEqual(len(before),len(after))
            for label in ("MODELS","SYSTEM","RECENT EVENTS","Latest","Live rate","F Refresh"):
                self.assertEqual(next(i for i,line in enumerate(before) if label in line),
                                 next(i for i,line in enumerate(after) if label in line))
            self.assertTrue(all(len(line)<100 for line in after))
            self.assertIn("~4939.6", "\n".join(after))
            self.assertIn("~ = wall-time estimate", "\n".join(after))
            self.assertIn("configured benchmark", "\n".join(after))
            short=live_frame(cfg,state,80,14,5).splitlines()
            self.assertTrue(all(len(line)<80 for line in short))
            self.assertIn("F Refresh",short[-1])
            self.assertEqual(refresh_interval("5"),5)
            for bad in ("nan","inf","0","301","oops"):
                with self.assertRaises(ValueError):
                    refresh_interval(bad)

    def test_live_terminal_keeps_menu_after_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp)
            cfg=test_selection.SelectionTests.make(self,tmp)
            cfg.raw["preload_auto"]=False
            cfg.raw["numbered_profiles"]={"1":"auto","2":"auto-power"}
            path=root/"config.json";path.write_text(json.dumps(cfg.raw))
            master,slave=pty.openpty()
            p=subprocess.Popen([sys.executable,"-B",str(pathlib.Path(__file__).with_name("local_llm_router.py")),"--config",str(path)],
                               stdin=slave,stdout=slave,stderr=slave)
            os.close(slave)
            def read_until(target):
                buf=b""; deadline=time.monotonic()+8
                while target not in buf and time.monotonic()<deadline:
                    if select.select([master],[],[],.2)[0]:
                        try: buf+=os.read(master,65536)
                        except OSError: break
                self.assertIn(target,buf)
            try:
                read_until(b"auto 5s")
                os.write(master,b"i")
                read_until(b"Refresh seconds [5]:")
                os.write(master,b"1\n")
                read_until(b"auto 1s")
                os.write(master,b"2")
                read_until(b"Selected: auto-power")
                self.assertIsNone(p.poll())
                os.write(master,b"q")
                self.assertEqual(p.wait(timeout=5),0)
            finally:
                if p.poll() is None:
                    p.terminate();p.wait(timeout=5)
                os.close(master)

    def test_busy_monitor_does_not_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = test_selection.SelectionTests.make(self,tmp)
            ctl = Controller(cfg)
            with ctl.exclusive():
                with self.assertRaises(Blocked):
                    with Controller(cfg).exclusive(wait=False):
                        self.fail("should not acquire active model lock")
                view = render(snapshot(cfg,ctl,hardware=False))
                self.assertIn("No router requests",view)

    def test_transition_reason_and_manual_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=test_selection.SelectionTests.make(self,tmp); ctl=Controller(cfg)
            with patch.object(ctl,"active",return_value="fast"), patch.object(ctl,"_activate"):
                ctl.transition_reason="upgrade: image"
                ctl.activate("power")
                ctl.choose("auto-power",preload=False)
            events=read_state(ctl.telemetry.path)["events"]
            self.assertEqual(events[0]["reason"],"upgrade: image")
            self.assertEqual(events[1]["action"],"selection")

class HTTPMonitorTests(unittest.TestCase):
    setUp=test_router.RouterTests.setUp
    tearDown=test_router.RouterTests.tearDown
    ask=test_router.RouterTests.ask
    def test_http_records_and_streaming(self):
        self.servers[0].mode="stream-ok"
        self.assertEqual(self.ask(stream=True)[0],200)
        self.servers[0].mode="oom"
        self.assertEqual(self.ask(text="private test prompt")[1],"power")
        deadline=time.monotonic()+2
        while True:
            state=read_state(pathlib.Path(self.tmp.name)/"monitor.json")
            if state.get("request",{}).get("ended") or time.monotonic()>=deadline:
                break
            time.sleep(.01)
        self.assertEqual(state["count"],2)
        self.assertEqual(state["outcomes"]["completed"],2)
        self.assertEqual(state["request"]["attempt"],2)
        self.assertEqual(state["request"]["model"],"power")
        self.assertNotIn("private test prompt",json.dumps(state))

    def test_muse_internal_stream_usage_not_forwarded(self):
        self.cfg.models["quick"]["monitor_muse_stats"]=True
        self.servers[0].mode="stream-usage"
        status,model,body=self.ask(stream=True)
        self.assertEqual(status,200)
        self.assertNotIn('"usage"',body)
        self.assertTrue(self.servers[0].received[-1]["stream_options"]["include_usage"])
        state=read_state(pathlib.Path(self.tmp.name)/"monitor.json")
        self.assertEqual(state["request"]["input"],31)
        self.assertEqual(state["request"]["cached_tokens"],5)
        status,model,body=self.ask(stream=True,stream_options={"include_usage":True})
        self.assertEqual(status,200)
        self.assertIn('"usage"',body)
