#!/usr/bin/env python3
"""Minimaler obs-websocket v5 Client. obsws.py <RequestType> '<json data>'"""
import json, sys, base64, hashlib, websocket
import os
cfg = json.load(open("/home/elias/.config/obs-studio/plugin_config/obs-websocket/config.json"))
if os.environ.get("OBS_PW"): cfg["server_password"] = os.environ["OBS_PW"]
_ws = None
def conn():
    global _ws
    if _ws: return _ws
    ws = websocket.create_connection(f"ws://127.0.0.1:{cfg['server_port']}", timeout=10)
    hello = json.loads(ws.recv())["d"]
    ident = {"rpcVersion": 1}
    a = hello.get("authentication")
    if a:
        sec = base64.b64encode(hashlib.sha256((cfg["server_password"] + a["salt"]).encode()).digest()).decode()
        ident["authentication"] = base64.b64encode(hashlib.sha256((sec + a["challenge"]).encode()).digest()).decode()
    ws.send(json.dumps({"op": 1, "d": ident})); json.loads(ws.recv())
    _ws = ws
    return ws
n = 0
def req(t, data=None):
    global n; n += 1
    ws = conn()
    ws.send(json.dumps({"op": 6, "d": {"requestType": t, "requestId": str(n), "requestData": data or {}}}))
    while True:
        m = json.loads(ws.recv())
        if m["op"] == 7 and m["d"]["requestId"] == str(n):
            return m["d"]
if __name__ == "__main__":
    print(json.dumps(req(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else None), ensure_ascii=False)[:4000])
