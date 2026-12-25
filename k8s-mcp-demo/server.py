"""A tiny MCP server meant to run as several copies (pods) in Kubernetes.

Its tools report which copy answered, so you can watch Kubernetes spread
requests across copies and replace copies that die.
"""

import os
import socket
from datetime import datetime, timezone

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

mcp = FastMCP(
    "k8s-demo",
    instructions="A demo server running in a local Kubernetes cluster.",
    version="1.1.0",
)

POD_NAME = socket.gethostname()  # In Kubernetes, the hostname is the pod's name.
STARTED_AT = datetime.now(timezone.utc)
visits = 0  # Kept in this copy's memory only: each pod counts separately.


@mcp.tool
def which_pod() -> dict:
    """Report which copy of the server (pod) handled this request."""
    return {
        "pod": POD_NAME,
        "node": os.environ.get("NODE_NAME", "unknown"),
        "pod_ip": os.environ.get("POD_IP", "unknown"),
        "running_since": STARTED_AT.isoformat(timespec="seconds"),
    }


@mcp.tool
def count_visit() -> dict:
    """Add one to this pod's visit counter and return it."""
    global visits
    visits += 1
    return {"pod": POD_NAME, "visits_to_this_pod": visits}


@mcp.tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(request: Request) -> JSONResponse:
    """Kubernetes calls this to check the server is alive and ready."""
    return JSONResponse({"status": "ok", "pod": POD_NAME})


if __name__ == "__main__":
    # Listen on all network interfaces so traffic from outside the container
    # arrives. Only accept the Host names this server is reached by.
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=8000,
        path="/mcp",
        stateless_http=True,  # Any copy can answer any request.
        show_banner=False,
        allowed_hosts=[
            "mcp-demo.default.svc.cluster.local",
            "mcp-demo.default.svc.cluster.local:*",
            "mcp-demo",
            "mcp-demo:*",
            "localhost:*",
            "127.0.0.1:*",
        ],
    )
