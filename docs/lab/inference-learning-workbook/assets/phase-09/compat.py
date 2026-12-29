"""Narrow adapter for the non-streaming text-only training lab on SR v0.4.0."""
import json
from starlette.responses import JSONResponse, Response

async def lab_response(request, call_next):
    response = await call_next(request)
    if (request.method != "POST" or request.url.path != "/v1/chat/completions"
        or response.status_code != 200
        or response.headers.get("content-type", "").split(";")[0] != "application/json"):
        return response
    body = b"".join([chunk async for chunk in response.body_iterator])
    data = json.loads(body)
    for choice in data.get("choices", []):
        if choice.get("weight_versions") is None:
            choice.pop("weight_versions", None)
    headers = {k:v for k,v in response.headers.items()
               if k.lower() not in {"content-length","content-type","transfer-encoding"}}
    headers["x-lab-adapter"]="omit-null-weight-versions"
    return JSONResponse(data,headers=headers)

