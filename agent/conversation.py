"""Model-driven tool choice and clip-scoped conversation state."""
from __future__ import annotations

import base64
import json
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import requests
from opentelemetry import trace

TRACER = trace.get_tracer(__name__)
TRACK_LABEL = re.compile(r"face_\d+")


class ConversationError(ValueError):
    pass


@lru_cache(maxsize=1)
def read_api_key(secret_id):
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        client = boto3.Session().client("secretsmanager")
        return client.get_secret_value(SecretId=secret_id)["SecretString"]
    except (BotoCoreError, ClientError, KeyError) as exc:
        raise ConversationError("Cannot read the OpenRouter credential") from exc


def choose_tool(message, candidates, name):
    key = os.environ.get("OPENROUTER_API_KEY")
    secret_id = os.environ.get("OPENROUTER_SECRET_ID")
    if not key and secret_id:
        key = read_api_key(secret_id)
    model = os.environ.get("OPENROUTER_MODEL")
    if not key or not model:
        raise ConversationError("Configure an OpenRouter credential and OPENROUTER_MODEL")
    properties = {"face_id": {"type": "string", "enum": candidates}} if candidates else {}
    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": (
                        f"Call {name} when the request warrants it. "
                        "When choosing a face, use only the exact label selected by the user."
                    )},
                    {"role": "user", "content": message},
                ],
                "tools": [{"type": "function", "function": {
                    "name": name,
                    "description": "Analyze the uploaded clip" if not candidates else "Swap the selected face track",
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                        "additionalProperties": False,
                    },
                }}],
                "provider": {"require_parameters": True},
                "max_tokens": 256,
            },
            timeout=30,
        )
        response.raise_for_status()
        reply = response.json()["choices"][0]["message"]
        calls = reply.get("tool_calls") or []
        if len(calls) != 1 or calls[0]["function"]["name"] != name:
            raise ConversationError(f"The model did not select {name}. Try again.")
        args = json.loads(calls[0]["function"]["arguments"])
        if not isinstance(args, dict) or set(args) != set(properties):
            raise ConversationError("The model returned invalid tool arguments")
        return args
    except (requests.RequestException, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise ConversationError("OpenRouter did not return a usable response") from exc


def candidate_preview(target, face):
    capture = cv2.VideoCapture(str(target))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, face["last_frame"])
        ok, frame = capture.read()
        if not ok:
            raise ConversationError("Could not read a candidate preview frame")
        height, width = frame.shape[:2]
        left, top, right, bottom = map(int, face["bbox"])
        crop = frame[max(top, 0):min(bottom, height), max(left, 0):min(right, width)]
        if not crop.size:
            raise ConversationError("Candidate preview is outside the frame")
        ratio = min(1, 240 / max(crop.shape[:2]))
        if ratio < 1:
            crop = cv2.resize(crop, None, fx=ratio, fy=ratio)
        ok, jpeg = cv2.imencode(".jpg", crop)
        if not ok:
            raise ConversationError("Could not encode a candidate preview")
        return base64.b64encode(jpeg).decode("ascii")
    finally:
        capture.release()


class Conversation:
    def __init__(self):
        self.lock = Lock()
        self.pending = None

    def start(self, session_id, message, source_bytes, target_bytes, engine):
        with self.lock:
            self.pending = None
            choose_tool(message, [], "analyze_clip")
            with tempfile.TemporaryDirectory() as temporary:
                target = Path(temporary) / "target.mp4"
                target.write_bytes(target_bytes)
                with TRACER.start_as_current_span("analyze_clip") as span:
                    span.set_attribute("ncnx.session_id", session_id)
                    candidates = [
                        {"face_id": face["face_id"], "preview_jpeg_b64": candidate_preview(target, face)}
                        for face in engine.analyze(target)
                    ]
                    span.set_attribute("ncnx.candidate_count", len(candidates))
            self.pending = (session_id, source_bytes, target_bytes, [face["face_id"] for face in candidates])
            return {
                "status": "choose_face",
                "message": "Which face should I swap? Choose one of the labeled candidates.",
                "candidates": candidates,
            }

    def finish(self, session_id, message, swap):
        with self.lock:
            if self.pending is None or self.pending[0] != session_id:
                raise ConversationError("Analyze a clip to start a new selection")
            _, source_bytes, target_bytes, candidates = self.pending
            if not TRACK_LABEL.fullmatch(message) or message not in candidates:
                raise ConversationError("Choose one of the track labels from this clip")
            args = choose_tool(message, candidates, "swap_face")
            if args["face_id"] != message:
                raise ConversationError("The model selected a different track. Try again.")
            with TRACER.start_as_current_span("swap_face") as span:
                span.set_attribute("ncnx.session_id", session_id)
                span.set_attribute("ncnx.face_id", message)
                result = swap(source_bytes, target_bytes, message)
            self.pending = None
            return {"status": "complete", "selected_face_id": message, **result}
