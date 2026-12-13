import json,sys,urllib.request
U="http://127.0.0.1:29292/mcp"
def rpc(method,params=None,i=[0]):
    i[0]+=1
    r=urllib.request.Request(U,json.dumps({"jsonrpc":"2.0","id":i[0],"method":method,"params":params or {}}).encode(),{"Content-Type":"application/json","Accept":"application/json, text/event-stream"})
    return json.loads(urllib.request.urlopen(r,timeout=60).read())
rpc("initialize",{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"hermes","version":"1"}})
if sys.argv[1]=="list":
    for t in rpc("tools/list")["result"]["tools"]:
        print("##",t["name"],"-",t.get("description","")[:300]); print("  ",json.dumps(t.get("inputSchema",{}).get("properties",{}))[:700])
else:
    r=rpc("tools/call",{"name":sys.argv[1],"arguments":json.loads(sys.argv[2] if len(sys.argv)>2 else "{}")})
    for c in r.get("result",{}).get("content",[]):
        print(c.get("text","")[:int(sys.argv[3]) if len(sys.argv)>3 else 6000] if c.get("type")=="text" else f"[{c.get('type')}]")
    if "error" in r: print(r["error"])
