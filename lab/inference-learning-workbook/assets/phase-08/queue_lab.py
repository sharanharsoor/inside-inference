"""Real HPA signal, temporary outage and recovery in an isolated Kind cluster."""
import json
import subprocess as sp
import threading
import time

BASE = "/apis/external.metrics.k8s.io/v1beta1/namespaces/inference-bridge/sim_outstanding"
CERT = """import urllib.request,base64
with urllib.request.urlopen('http://queue-adapter:9091/cert', timeout=5) as response:
    print(base64.b64encode(response.read()).decode())"""


def exercise(lab):
    k = lab.k
    sim = (lab.ASSETS / "sim.yaml").read_text().replace("LOCAL_SIM_IMAGE",lab.IMAGE)
    sim = sim.replace("--mode=echo","--mode=echo\n            - --max-num-seqs=1\n            - --time-to-first-token=450ms")
    k("apply","-f","-",body=sim)
    k("apply","-f","-",body=(lab.ASSETS / "queue.yaml").read_text().replace("LOCAL_SIM_IMAGE",lab.IMAGE))
    lab.rollout("replica")
    lab.rollout("queue-adapter")
    lab.wait_for(lambda: lab.endpoints("replica"),lambda r:len(r)==1)
    lab.wait_for(lambda: lab.endpoints("queue-source"),lambda r:len(r)==1)
    time.sleep(3)
    ca = k("exec","deploy/inference-bridge","--","python","-c",CERT)
    # The test adapter generates its own ephemeral certificate in RAM.
    # The only material registered with Kubernetes here is the public certificate.
    spec = {"apiVersion":"apiregistration.k8s.io/v1", "kind":"APIService",
            "metadata":{"name":"v1beta1.external.metrics.k8s.io"},
            "spec":{"service":{"name":"queue-adapter","namespace":lab.NS,"port":443},
                    "group":"external.metrics.k8s.io","version":"v1beta1",
                    "groupPriorityMinimum":100, "versionPriority":100, "caBundle":ca}}
    lab.run(*lab.kc,"create","-f","-",body=json.dumps(spec))
    lab.run(*lab.kc,"wait","--for=condition=Available","apiservice/v1beta1.external.metrics.k8s.io","--timeout=55s")
    lab.save("before",lab.pods("replica"))
    first = lab.sample("initial",1)[0]["pod"]
    k("apply","-f",str(lab.ASSETS/"hpa.yaml"))
    data = lab.data
    data["parameters"] = {"clients":6,"burst_seconds":46,"simulated_delay_ms":450,
        "max_num_seqs":1,"min_replicas":1,"max_replicas":2,"average_target":2,
        "metric":"sum of running and waiting on all discovered replicas","down_stabilization_seconds":15}
    data["timeline"] = []
    data["clients"] = []
    data["milestones"] = {}
    origin = time.monotonic()

    def stamp():
        return round(time.monotonic()-origin,3)

    def mark(name):
        data["milestones"].setdefault(name,stamp())
        print("Milestone",name,data["milestones"][name],flush=True)

    def observe():
        api = sp.run([*lab.kc,"--request-timeout=5s","get","--raw",BASE],
                     timeout=9,text=True,capture_output=True)
        total = int(json.loads(api.stdout)["items"][0]["value"]) if api.returncode==0 else None
        hpa = json.loads(k("get","hpa","queue-lab","-o","json")).get("status",{})
        status = next((c for c in hpa.get("conditions",[]) if c["type"]=="ScalingActive"),{})
        deploy = json.loads(k("get","deploy/replica","-o","json"))
        current_metric = hpa.get("currentMetrics") or [{}]
        row = {"s":stamp(),"external_metric":total,"active":status.get("status"),
               "reason":status.get("reason"),"hpa_target":hpa.get("desiredReplicas"),
               "hpa_average":current_metric[0].get("external",{}).get("current",{}).get("averageValue"),
               "deployment_desired":deploy["spec"]["replicas"],"ready":deploy["status"].get("readyReplicas",0),
               "traffic_endpoints":lab.endpoints("replica"),
               "metric_endpoints":lab.endpoints("queue-source")}
        data["timeline"].append(row)
        print("State",row,flush=True)
        lab.args.output.write_text(json.dumps(data,indent=2)+"\n")
        return row

    def until(predicate,limit):
        stop=time.monotonic()+limit
        while True:
            state=observe()
            if predicate(state):
                return state
            if time.monotonic()>stop:
                raise TimeoutError(f"HPA wait failed at {state}")
            time.sleep(1.6)

    def selector(value):
        k("patch","svc/queue-source","--type=merge","-p",json.dumps({"spec":{"selector":{"app":value}}}))

    def collect(proc):
        for line in proc.stdout:
            row=json.loads(line)
            row["observed_s"]=stamp()
            data["clients"].append(row)
            if row.get("pod") and row["pod"]!=first and "additional_reply" not in data["milestones"]:
                mark("additional_reply")

    until(lambda r:r["active"]=="True" and r["external_metric"]==0 and r["ready"]==1,65)
    mark("idle")
    cmd=[*lab.kc,"-n",lab.NS,"exec","-i","deploy/inference-bridge","--","python","-u","-","46"]
    proc=sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE,text=True)
    mark("burst")
    proc.stdin.write((lab.ASSETS/"queue_clients.py").read_text())
    proc.stdin.close()
    reader=threading.Thread(target=collect,args=(proc,),daemon=True)
    reader.start()
    try:
        until(lambda r:(r["external_metric"] or 0)>2,16)
        mark("load_observed")
        until(lambda r:r["deployment_desired"]==2 and r["hpa_target"]==2,35)
        mark("scale_up")
        until(lambda r:r["ready"]==2 and len(r["traffic_endpoints"])==2,32)
        mark("ready_two")
        until(lambda r:"additional_reply" in data["milestones"],22)
        lab.collect_metrics("during_load")
        mark("hide_signal")
        selector("lab-no-match")
        until(lambda r:not r["metric_endpoints"] and r["external_metric"] is None,20)
        mark("metric_unavailable")
        until(lambda r:r["active"]=="False" and r["deployment_desired"]==2,42)
        mark("hpa_lost_signal")
        until(lambda r:proc.poll() is not None,60)
        reader.join(timeout=4)
        if proc.wait(timeout=4)!=0 or reader.is_alive():
            raise RuntimeError("Client process failed to finish")
        mark("drained")
        lab.collect_metrics("drained_metrics")
        lab.sample("during_outage",1)
        # Keep the outage long enough for a controller sync after load drains.
        hold=stamp()
        until(lambda r:r["s"]-hold>=17 and r["active"]=="False" and r["ready"]==2,35)
        mark("restore_signal")
        selector("replica")
        until(lambda r:r["external_metric"]==0,20)
        mark("metric_restored")
        until(lambda r:r["active"]=="True" and r["hpa_target"]==1 and r["deployment_desired"]==1,65)
        mark("scale_down")
        until(lambda r:r["ready"]==1 and len(r["traffic_endpoints"])==1,38)
        mark("ready_one")
        time.sleep(3)
        lab.sample("recovered",1)
        lab.save("final",lab.pods("replica"))
        events=json.loads(k("get","events","--field-selector","involvedObject.name=queue-lab","-o","json"))["items"]
        lab.save("hpa_events", [dict(reason=e["reason"],count=e.get("count",1),
                    rescale=e["message"] if e["reason"]=="SuccessfulRescale" else None) for e in events])
        assert data["clients"] and any(r.get("pod")!=first and r.get("echo") for r in data["clients"])
        assert len(data["final"])==1 and all(m["vllm:num_requests_waiting"]==m["vllm:num_requests_running"]==0
                                       for m in data["drained_metrics"].values())
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=6)
