import contextlib
import http.client
import json
import pathlib
import tempfile
import os
import fcntl
import socket
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from local_llm_router import App, Config, Planner, Blocked, Controller, make_server, prompt_features, normalize, UnixServer, same_process, proc_identity, infer_session


class FakeController:
    def __init__(self):
        self.calls = []
        self.block = False

    @contextlib.contextmanager
    def exclusive(self):
        yield

    @contextlib.contextmanager
    def lease(self, model):
        yield

    def activate(self, model):
        self.calls.append(model)
        if self.block:
            raise Blocked("GPU busy")


class Backend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append(payload)
        mode = self.server.mode
        if mode in ("oom","executor-failure"):
            body = b'{"error":{"message":"CUDA out of memory"}}' if mode == "oom" else b'{"error":{"message":"Generation failed: executor failed to execute the batch"}}'
            self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif mode in ("role-then-crash", "content-then-crash", "tool-then-crash", "stream-ok", "stream-usage"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
            if mode in ("content-then-crash", "stream-ok", "stream-usage"):
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
            if mode == "tool-then-crash":
                self.wfile.write(b'data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}\n\n')
            if mode == "stream-usage" and payload.get("stream_options", {}).get("include_usage"):
                self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":31,"completion_tokens":6,"prompt_tokens_details":{"cached_tokens":5}}}\n\n')
            if mode in ("stream-ok","stream-usage"):
                self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()
            self.close_connection = True
        elif mode == "bad":
            body = b'{"error":{"message":"invalid input"}}'
            self.send_response(400)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = json.dumps({"model":payload["model"],"choices":[{"message":{"content":"ok"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def threaded(server):
    t=threading.Thread(target=server.serve_forever,daemon=True)
    t.start()
    return server


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.servers = []
        for _ in range(3):
            srv=threaded(ThreadingHTTPServer(("127.0.0.1",0), Backend))
            srv.mode="ok"; srv.received=[]
            self.servers.append(srv)
        models=[]
        for i,(name,ctx,vision,tools) in enumerate([("quick",4096,False,False),("power",32768,True,True),("long",131072,True,True)]):
            models.append(dict(id=name,number=i+1,context=ctx,vision=vision,tools=tools,backend_model=name+"-internal",
                base_url="http://127.0.0.1:"+str(self.servers[i].server_port),
                command=["/does/not/run"],default_output=128, aliases=["old-quick"] if i==0 else []))
        self.raw=dict(state_dir=self.tmp.name,models=models,profiles={"auto":["quick","power","long"],"auto-from-power":["power","long"]},max_attempts=2)
        self.cfg=Config(self.raw); self.ctl=FakeController()
        self.router=threaded(make_server(App(self.cfg,self.ctl)))

    def tearDown(self):
        for s in [self.router,*self.servers]:
            s.shutdown();s.server_close()
        self.tmp.cleanup()

    def ask(self, model="auto", text="hello", stream=False, headers=None, **extra):
        d={"model":model,"messages":[{"role":"user","content":text}],"max_tokens":64,"stream":stream,**extra}
        c=http.client.HTTPConnection("127.0.0.1",self.router.server_port,timeout=4)
        try:
            c.request("POST","/v1/chat/completions",json.dumps(d),{"Content-Type":"application/json",**(headers or {})})
            r=c.getresponse()
            return r.status,r.getheader("X-LocalLLM-Model"),r.read().decode()
        finally:
            c.close()

    def test_list(self):
        c=http.client.HTTPConnection("127.0.0.1",self.router.server_port)
        c.request("GET","/v1/models")
        d=json.load(c.getresponse())
        c.close()
        self.assertEqual({m["id"] for m in d["data"]},{"quick","power","long","old-quick","auto","auto-from-power"})

    def test_manual_alias(self):
        self.assertEqual(self.ask("old-quick")[:2],(200,"quick"))
        self.assertEqual(self.servers[0].received[0]["model"],"quick-internal")

    def test_image_tools_and_length(self):
        self.assertEqual(self.ask(text=[{"type":"text","text":"image please"},{"type":"image_url","image_url":{"url":"data:image/png;base64,"+"a"*50000}}])[:2],(200,"power"))
        self.assertEqual(self.ask(tools=[{"type":"function","function":{"name":"test","parameters":{"type":"object"}}}])[:2],(200,"power"))
        self.assertEqual(self.ask(text="abcdef"*25000)[:2],(200,"long"))
        self.assertEqual(self.ask(model="quick",text=[{"type":"image_url","image_url":{"url":"example"}}])[0],400)

    def test_session_promote_reset_and_start(self):
        header={"X-LocalLLM-Session":"A"}
        self.assertEqual(self.ask(headers=header)[1],"quick")
        self.assertEqual(self.ask(headers=header,text="abc"*5000)[1],"power")
        self.assertEqual(self.ask(headers=header)[1],"power")
        self.assertEqual(self.ask(headers={"X-LocalLLM-Session":"B"})[1],"quick")
        self.assertEqual(self.ask(headers={**header,"X-LocalLLM-New-Session":"1"})[1],"quick")
        self.assertEqual(self.ask("auto-from-power",headers=header)[1],"power")
        self.assertEqual(self.ask(headers=header)[1],"quick")

    def test_inferred_session(self):
        start={"messages":[{"role":"system","content":"prefix"},{"role":"user","content":"hello"}]}
        ident,reset=infer_session(start)
        self.assertTrue(reset)
        continued={"messages":start["messages"]+[{"role":"assistant","content":"hi"},{"role":"user","content":"next"}]}
        self.assertEqual(infer_session(continued),(ident,False))
        changed={"messages":[{"role":"user","content":"different"}]}
        self.assertNotEqual(infer_session(changed)[0],ident)
        self.assertEqual(infer_session({"messages":[{"role":"assistant","content":"compacted"}]}),(None,False))

    def test_current_compatibility(self):
        cfg=Config({**self.raw,"current_profile":"auto"})
        planner=Planner(cfg)
        self.assertEqual(planner.plan("current",{"messages":[{"role":"user","content":"hello"}]},resident="power")[0],["power"])
        self.assertEqual(planner.plan("current",{"messages":[{"role":"user","content":"hello"}]})[0],["quick","power"])
        self.assertIn("current",{m["id"] for m in cfg.public_models()})

    def test_oom_retry(self):
        self.servers[0].mode="oom"
        self.assertEqual(self.ask()[:2],(200,"power"))
        self.assertEqual(self.ctl.calls,["quick","power"])
        self.assertEqual(self.servers[0].received[0]["messages"],self.servers[1].received[0]["messages"])

    def test_executor_failure_retry(self):
        self.servers[0].mode="executor-failure"
        self.assertEqual(self.ask()[:2],(200,"power"))
        self.assertEqual(self.ctl.calls,["quick","power"])

    def test_manual_no_retry_and_budget(self):
        self.servers[0].mode="oom"
        self.assertEqual(self.ask("quick")[0],503)
        self.assertEqual(self.ctl.calls,["quick"])
        self.servers[1].mode="oom"
        self.assertEqual(self.ask()[0],503)
        self.assertEqual(self.ctl.calls,["quick","quick","power"])

    def test_no_retry_on_bad_request_or_blocked(self):
        self.servers[0].mode="bad"
        self.assertEqual(self.ask()[0],400)
        self.assertEqual(self.ctl.calls,["quick"])
        self.ctl.block=True
        self.assertEqual(self.ask()[0],503)
        self.assertEqual(self.ctl.calls,["quick","quick"])

    def test_stream_before_first_content_fallback(self):
        self.servers[0].mode="role-then-crash"
        self.servers[1].mode="stream-ok"
        status,actual,body=self.ask(stream=True)
        self.assertEqual((status,actual),(200,"power"))
        self.assertEqual(self.ctl.calls,["quick","power"])
        self.assertEqual(body.count('"role":"assistant"'),1)
        self.assertIn("[DONE]",body)

    def test_stream_content_or_tool_no_fallback(self):
        for mode in ("content-then-crash","tool-then-crash"):
            self.ctl.calls.clear(); self.servers[0].mode=mode
            status,actual,body=self.ask(stream=True)
            self.assertEqual((status,actual),(200,"quick"))
            self.assertEqual(self.ctl.calls,["quick"])
            self.assertNotIn("[DONE]",body)

    def test_localonly_config(self):
        raw=json.loads(json.dumps(self.raw));raw["models"][0]["base_url"]="https://example.org:443"
        with self.assertRaises(ValueError):
            Config(raw)

    def test_token_estimate_excludes_image_data(self):
        p=lambda n: {"messages":[{"content":[{"type":"image_url","image_url":{"url":"a"*n}}]}]}
        self.assertEqual(prompt_features(p(1)),prompt_features(p(100000)))

    def test_normalize(self):
        payload={"model":"auto","router_session":"abc","max_completion_tokens":5,"reasoning_effort":"high"}
        m={**self.cfg.models["power"],"max_tokens_field":"max_tokens","thinking":"qwen4"}
        r=normalize(payload,m)
        self.assertEqual(r["chat_template_kwargs"]["reasoning_effort"],"high")
        self.assertEqual(r["max_tokens"],5)
        self.assertNotIn("router_session",r)
        self.assertEqual(payload["model"],"auto")
        muse = normalize({**payload,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":False}}, {**m,"thinking":"muse"})
        self.assertEqual(muse["reasoning_effort"],"low")
        self.assertNotIn("chat_template_kwargs",muse)


class ProcessTests(unittest.TestCase):
    def test_real_process_load_verify_unload(self):
        # A short-lived, GPU-free local server, started and stopped by the real driver.
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            program = """from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
class H(BaseHTTPRequestHandler):
 def do_GET(self):
  self.send_response(200);self.end_headers();self.wfile.write(b'{"data":[{"id":"test-model"}]}')
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()"""
            cfg = Config({"state_dir":tmp,"models":[{"id":"test-model","context":4096,
                "base_url":f"http://127.0.0.1:{port}","command":[sys.executable,"-c",program,str(port)],"startup_timeout":10}]})
            ctl=Controller(cfg)
            try:
                with ctl.exclusive():
                    ctl.activate("test-model")
                    self.assertEqual(ctl.active(),"test-model")
                    self.assertTrue(ctl.healthy(cfg.models["test-model"]))
                    ident=ctl.process_state()["identity"]
                    self.assertTrue(same_process(ident))
                    with ctl.lease("test-model"):
                        pass
                    ctl.unload()
                    self.assertIsNone(ctl.active())
                    self.assertFalse(same_process(ident))
            finally:
                ctl.unload()

    def test_foreign_listener_not_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as other:
                other.bind(("127.0.0.1",0));other.listen()
                port=other.getsockname()[1]
                cfg=Config({"state_dir":tmp,"models":[{"id":"test","context":4096,
                    "base_url":f"http://127.0.0.1:{port}","command":["/not-run"]}]})
                ctl=Controller(cfg)
                with self.assertRaises(Blocked):
                    ctl.activate("test")
                with socket.create_connection(("127.0.0.1",port),timeout=1):
                    pass

    def test_native_lease_holds_legacy_shared_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp); mod=root/"host.py"; lock=root/"control.lock"
            mod.write_text("def managed_model_states():\n return []\n");lock.touch()
            cfg=Config({"state_dir":str(root/"state"),"legacy":{"command":["/not-run"],"module":str(mod),"lock":str(lock)},
                "models":[{"id":"native","driver":"process","context":4096,"base_url":"http://127.0.0.1:1","command":["/not-run"]}]})
            ctl=Controller(cfg)
            with patch.object(ctl,"active",return_value="native"), ctl.lease("native"), lock.open("r") as other:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with lock.open("r") as other:
                fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def test_unix_socket_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=str(pathlib.Path(tmp)/"router.sock")
            cfg=Config({"state_dir":tmp,"models":[{"id":"test","context":4096,
                "base_url":"http://127.0.0.1:1","command":["/not-run"]}]})
            server=threaded(UnixServer(path,App(cfg,FakeController())))
            try:
                self.assertEqual(pathlib.Path(path).stat().st_mode & 0o777,0o600)
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(3); client.connect(path); client.sendall(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    data=b""
                    while chunk:=client.recv(4096):
                        data+=chunk
                    self.assertIn(b'"id": "test"',data)
            finally:
                server.shutdown();server.server_close()


if __name__=="__main__":
    unittest.main()
