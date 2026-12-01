"""MQTT publisher of detector decisions (Python backend; the DL Streamer backend uses gvametapublish).

Every frame is published as JSON on ``<topic>`` (QoS 0): the same schema as the JSON metadata
(``FrameResult.to_dict()``) plus ``published_unix`` (wall clock, for latency measurement).
Each change of the alarm state is also published on ``<topic>/alert`` with QoS 1 and the retain
flag, so a signal controller that connects later still sees the current state:
``{"active": bool, "frame_index": int, "timestamp_ms": float, "published_unix": float}``.

Requires ``paho-mqtt`` (imported lazily, so the rest of the pipeline does not depend on it).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

log = logging.getLogger(__name__)


def parse_address(address: str, default_port: int = 1883) -> tuple[str, int]:
    """Split ``host[:port]`` (an optional ``mqtt://`` prefix is accepted)."""
    address = address.split("://", 1)[-1]
    host, _, port = address.rpartition(":")
    if not host:
        return port or "localhost", default_port
    return host, int(port)


class MqttPublisher:
    """Thin wrapper over a paho-mqtt client with a background network thread."""

    def __init__(self, address: str, topic: str = "lamki/emergency", client_id: str | None = None,
                 connect_timeout: float = 5.0) -> None:
        """Connect to the broker at ``address`` (``host:port``); raises RuntimeError if it is unreachable."""
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("MQTT publishing needs the paho-mqtt package (pip install paho-mqtt)") from exc
        self.topic = topic
        host, port = parse_address(address)
        self._connected = threading.Event()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id or f"lamki-{int(time.time() * 1e3)}")
        self.client.on_connect = lambda c, u, f, rc, p=None: self._connected.set()
        try:
            self.client.connect(host, port, keepalive=30)
        except OSError as exc:
            raise RuntimeError(f"cannot connect to the MQTT broker at {host}:{port}: {exc}") from exc
        self.client.loop_start()
        if not self._connected.wait(connect_timeout):
            self.client.loop_stop()
            raise RuntimeError(f"MQTT broker at {host}:{port} did not answer")
        self._alert: bool | None = None
        log.info("Publishing detections to mqtt://%s:%d/%s", host, port, topic)

    def publish(self, topic: str, payload: dict[str, Any], qos: int = 0, retain: bool = False) -> None:
        """Publish one JSON message (adds ``published_unix``)."""
        payload = dict(payload, published_unix=time.time())
        self.client.publish(topic, json.dumps(payload, separators=(",", ":")), qos=qos, retain=retain)

    # The two methods below give the same interface as ``JsonMetadataWriter``.
    def write(self, result) -> None:
        """Publish a ``FrameResult`` and, on a change of the alarm state, the alert message."""
        d = result.to_dict()
        self.publish(self.topic, d)
        active = bool(d.get("emergency_active"))
        if active != self._alert:
            self._alert = active
            self.publish(f"{self.topic}/alert", {"active": active, "frame_index": d["frame_index"],
                                                 "timestamp_ms": d["timestamp_ms"]}, qos=1, retain=True)

    def close(self, summary: dict[str, Any] | None = None) -> None:
        """Flush and disconnect."""
        try:
            if summary is not None:
                self.publish(f"{self.topic}/summary", summary, qos=1)
            time.sleep(0.05)
            self.client.disconnect()
        finally:
            self.client.loop_stop()
