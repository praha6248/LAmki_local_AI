"""Minimal MQTT 3.1.1 broker (asyncio, standard library only) for the closed-loop demo.

Used when no mosquitto is installed. Supports what the demo needs: CONNECT/CONNACK,
PUBLISH with QoS 0 and 1 (QoS 1 is acknowledged with PUBACK and forwarded as QoS 0 or 1),
retained messages, SUBSCRIBE/SUBACK with ``+`` and ``#`` wildcards, UNSUBSCRIBE, PINGREQ and
DISCONNECT. No authentication, no persistence, no QoS 2, no will messages: a local test broker,
not a production one (use mosquitto there; the clients are standard MQTT and work unchanged).

  python sim/carla/mqtt_broker.py --port 1883
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import struct

log = logging.getLogger("mini_broker")


def topic_matches(flt: str, topic: str) -> bool:
    """MQTT topic filter matching with ``+`` and ``#``."""
    f, t = flt.split("/"), topic.split("/")
    for i, part in enumerate(f):
        if part == "#":
            return True
        if i >= len(t) or (part != "+" and part != t[i]):
            return False
    return len(f) == len(t)


def _enc_len(n: int) -> bytes:
    out = bytearray()
    while True:
        b, n = n % 128, n // 128
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _str(b: bytes, i: int) -> tuple[str, int]:
    n = struct.unpack_from("!H", b, i)[0]
    return b[i + 2:i + 2 + n].decode("utf-8", "replace"), i + 2 + n


class Broker:
    def __init__(self):
        self.clients: dict[asyncio.StreamWriter, dict[str, int]] = {}
        self.retained: dict[str, tuple[bytes, int]] = {}
        self.next_mid = 1

    def _publish_packet(self, topic: str, payload: bytes, qos: int, retain: bool) -> bytes:
        tb = topic.encode()
        body = struct.pack("!H", len(tb)) + tb
        if qos:
            self.next_mid = self.next_mid % 65535 + 1
            body += struct.pack("!H", self.next_mid)
        body += payload
        return bytes([0x30 | (qos << 1) | int(retain)]) + _enc_len(len(body)) + body

    def route(self, topic: str, payload: bytes, qos: int):
        for w, subs in list(self.clients.items()):
            q = max((sq for f, sq in subs.items() if topic_matches(f, topic)), default=None)
            if q is None:
                continue
            try:
                w.write(self._publish_packet(topic, payload, min(q, qos), False))
            except Exception:
                pass

    async def handle(self, r: asyncio.StreamReader, w: asyncio.StreamWriter):
        self.clients[w] = {}
        cid = "?"
        try:
            while True:
                h = await r.readexactly(1)
                n, mult = 0, 1
                while True:
                    b = (await r.readexactly(1))[0]
                    n += (b & 0x7F) * mult
                    mult *= 128
                    if not b & 0x80:
                        break
                body = await r.readexactly(n) if n else b""
                typ, flags = h[0] >> 4, h[0] & 0x0F
                if typ == 1:  # CONNECT
                    _, i = _str(body, 0)
                    i += 4  # level, flags, keepalive
                    cid, _ = _str(body, i)
                    w.write(b"\x20\x02\x00\x00")
                    log.info("connect %s", cid)
                elif typ == 3:  # PUBLISH
                    qos, retain = (flags >> 1) & 3, flags & 1
                    topic, i = _str(body, 0)
                    if qos:
                        mid = body[i:i + 2]
                        i += 2
                        w.write(b"\x40\x02" + mid)
                    payload = body[i:]
                    if retain:
                        if payload:
                            self.retained[topic] = (payload, min(qos, 1))
                        else:
                            self.retained.pop(topic, None)
                    self.route(topic, payload, min(qos, 1))
                elif typ == 4:  # PUBACK from a subscriber
                    pass
                elif typ == 8:  # SUBSCRIBE
                    mid = body[:2]
                    i, codes = 2, bytearray()
                    new = []
                    while i < len(body):
                        flt, i = _str(body, i)
                        q = min(body[i] & 3, 1)
                        i += 1
                        self.clients[w][flt] = q
                        codes.append(q)
                        new.append((flt, q))
                    w.write(b"\x90" + _enc_len(2 + len(codes)) + mid + bytes(codes))
                    for flt, q in new:
                        for topic, (payload, rq) in self.retained.items():
                            if topic_matches(flt, topic):
                                w.write(self._publish_packet(topic, payload, min(q, rq), True))
                elif typ == 10:  # UNSUBSCRIBE
                    mid, i = body[:2], 2
                    while i < len(body):
                        flt, i = _str(body, i)
                        self.clients[w].pop(flt, None)
                    w.write(b"\xb0\x02" + mid)
                elif typ == 12:  # PINGREQ
                    w.write(b"\xd0\x00")
                elif typ == 14:  # DISCONNECT
                    break
                await w.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            self.clients.pop(w, None)
            log.info("disconnect %s", cid)
            try:
                w.close()
            except Exception:
                pass


async def serve(host: str, port: int):
    b = Broker()
    srv = await asyncio.start_server(b.handle, host, port)
    log.info("mini MQTT broker on %s:%d", host, port)
    async with srv:
        await srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--log-level", default="WARNING")
    a = ap.parse_args()
    logging.basicConfig(level=a.log_level, format="%(asctime)s broker %(message)s")
    try:
        asyncio.run(serve(a.host, a.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
