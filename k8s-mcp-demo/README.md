# k8s-mcp-demo

A tiny MCP server run as two copies (pods) in a local Kubernetes cluster
(OrbStack), with Claude Code connected to it.

| File | What it is |
|---|---|
| `server.py` | The MCP server, built with [FastMCP](https://gofastmcp.com). Tools: `which_pod`, `count_visit`, `add`. |
| `pyproject.toml`, `uv.lock` | The Python packages it needs (`fastmcp==4.2.11`), with exact locked versions. |
| `Dockerfile` | Recipe that packages the server into a container image. |
| `k8s.yaml` | Tells Kubernetes what to run: a Deployment (2 copies) and a Service (one address for both). |
| `redis.yaml` | Redis 8 from Docker Hub: 1 pod and a Service at `redis:6379`. Data is kept in memory only. |

## Run it on your Mac (no Kubernetes)

```sh
uv run python server.py                 # serves http://localhost:8000/mcp
```

## Run it in Kubernetes

```sh
docker build -t mcp-demo:1.1 .          # package the app
kubectl apply -f k8s.yaml               # ask Kubernetes to run it
kubectl get pods -l app=mcp-demo        # see the copies
```

The server is at `http://mcp-demo.default.svc.cluster.local/mcp`. Connect
Claude Code to it with:

```sh
claude mcp add --transport http k8s-demo http://mcp-demo.default.svc.cluster.local/mcp
```

## Things to try

```sh
kubectl delete pod <one-pod-name>                 # Kubernetes replaces it
kubectl scale deployment mcp-demo --replicas=4    # run 4 copies
kubectl logs -l app=mcp-demo --prefix             # read every copy's logs
```

After changing `server.py`, rebuild with a new tag (for example
`mcp-demo:1.2`), update `image:` in `k8s.yaml`, and run `kubectl apply -f
k8s.yaml` again. Kubernetes swaps copies one at a time, so the server stays up.

## Remove it

```sh
kubectl delete -f k8s.yaml
claude mcp remove k8s-demo -s local
```
