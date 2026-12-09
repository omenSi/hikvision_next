"""Local RTSP relay that decrypts Hikvision stream-encrypted video and audio.

With "stream encryption" enabled, Hikvision devices AES-128-ECB encrypt part of
their H.264/H.265 video, keyed with the device verification code zero-padded
to 16 bytes. Encrypted NAL units are flagged by an RTP header extension with
profile 0x4000 on every packet that carries them. Only whole 16-byte blocks of
the first 4096 bytes after the NAL header are encrypted, contiguous across the
fragments of a fragmented NAL unit. Raw audio (G.711, G.726...) is encrypted
the same way, each RTP payload on its own.

The relay is an RTSP proxy for one device. Clients (Home Assistant's stream
worker, go2rtc) connect to it on the loopback interface, it forwards their
requests to the device and decrypts the video on the way back.

Security:
- listens on 127.0.0.1 only, on a random port
- every request must carry Digest credentials that are randomly generated at
  every start and that only Home Assistant gets, as part of the stream URL
- the relay logs in to the device itself; the device credentials are never put
  in the relay URL
- only paths of the device's own streams are forwarded, only to that device
- TCP interleaved transport only, so video never leaves the loopback interface
- the verification code and credentials are never logged
- input from both sides is length-checked and buffering is bounded
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import suppress
import hashlib
import logging
import re
import secrets
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

_LOGGER = logging.getLogger(__name__)

RELAY_HOST = "127.0.0.1"
ENCRYPTION_EXTENSION_PROFILE = 0x4000
ENCRYPTED_BYTES = 4096
BLOCK = 16

MAX_HEADER_BYTES = 16 * 1024
MAX_BODY_BYTES = 64 * 1024
MAX_PENDING_PACKETS = 128
MAX_AUTH_FAILURES = 3
CONNECT_TIMEOUT = 10

_PATH_RE = re.compile(r"^/Streaming/channels/\d+(/[^\s?#]*)?(\?[^\s#]*)?$", re.IGNORECASE)
_AUTH_PARAM_RE = re.compile(r'(\w+)\s*=\s*(?:"([^"]*)"|([^\s,]+))')
_INTERLEAVED_RE = re.compile(r"interleaved\s*=\s*(\d+)", re.IGNORECASE)
_RTPMAP_RE = re.compile(r"^a=rtpmap:(\d+)\s+([A-Za-z0-9_.-]+)/", re.IGNORECASE | re.MULTILINE)

CODEC_H264 = "H264"
CODEC_H265 = "H265"
# audio whose RTP payload is just samples, encrypted like a NAL body without header
RAW_AUDIO_CODECS = ("PCMU", "PCMA", "G722", "L16", "G726")
STATIC_PAYLOAD_TYPES = {0: "PCMU", 8: "PCMA", 9: "G722", 10: "L16", 11: "L16"}


def verification_code_key(code: str) -> bytes:
    """Return the AES key for a device verification code."""
    key = code.encode("ascii")
    if not 0 < len(key) <= BLOCK:
        raise ValueError("verification code must be 1 to 16 ASCII characters")
    return key.ljust(BLOCK, b"\0")


def _md5(value: str) -> str:
    return hashlib.md5(value.encode()).hexdigest()  # noqa: S324 - required by RTSP Digest


def _parse_auth_params(value: str) -> dict[str, str]:
    return {m[1].lower(): m[2] if m[2] is not None else m[3] for m in _AUTH_PARAM_RE.finditer(value)}


class NalDecryptor:
    """Decrypt the encrypted NAL units of one RTP video stream, packet by packet.

    Packets of an encrypted fragmented NAL unit are held back until its first
    4096 bytes have arrived, as an AES block can span two packets.
    """

    def __init__(self, key: bytes, codec: str) -> None:
        self._cipher = Cipher(algorithms.AES(key), modes.ECB())
        self._h265 = codec == CODEC_H265
        self._pending: list[tuple[bytearray, int, int]] = []  # packet, body start, body end
        self._pending_bytes = 0
        self._skip_rest = False  # rest of the current NAL unit is past the encrypted part

    def process(self, packet: bytes) -> list[bytes]:
        """Process one RTP packet, return the packets ready to be sent on."""
        parsed = self._parse(packet)
        if parsed is None:
            return [*self._flush(), packet]
        encrypted, payload_start, payload_end = parsed
        payload = packet[payload_start:payload_end]

        fu = self._fragment(payload)
        if fu is None:  # single NAL unit (or aggregation packet, sent on as is)
            out = self._flush()
            self._skip_rest = False
            header = 2 if self._h265 else 1
            if encrypted and self._single_nal(payload):
                buf = bytearray(packet)
                self._decrypt_spans(buf, [(payload_start + header, payload_end)], payload_end - payload_start - header)
                out.append(bytes(buf))
            else:
                out.append(packet)
            return out

        start, end, body_offset = fu
        out: list[bytes] = []
        if start:
            out = self._flush()
            self._skip_rest = False
        if not encrypted or self._skip_rest or (not start and not self._pending):
            # plain fragment, past the encrypted part, or the start was missed
            out.extend(self._flush())
            out.append(packet)
            if end:
                self._skip_rest = False
            return out

        self._pending.append((bytearray(packet), payload_start + body_offset, payload_end))
        self._pending_bytes += payload_end - payload_start - body_offset
        if end or self._pending_bytes >= ENCRYPTED_BYTES or len(self._pending) >= MAX_PENDING_PACKETS:
            out.extend(self._flush())
            self._skip_rest = not end
        return out

    def _flush(self) -> list[bytes]:
        """Decrypt and return the held back packets."""
        if not self._pending:
            return []
        spans = [(start, end) for _, start, end in self._pending]
        packets = [packet for packet, _, _ in self._pending]
        self._decrypt_spans(packets, spans, self._pending_bytes)
        self._pending = []
        self._pending_bytes = 0
        return [bytes(p) for p in packets]

    def _decrypt_spans(self, packets: list[bytearray] | bytearray, spans: list[tuple[int, int]], total: int) -> None:
        """Decrypt the leading whole blocks of the NAL body spread over spans of packets."""
        if isinstance(packets, bytearray):
            packets = [packets]
        length = min(total, ENCRYPTED_BYTES) // BLOCK * BLOCK
        if length <= 0:
            return
        data = bytearray()
        for packet, (start, end) in zip(packets, spans):
            data += packet[start:end]
            if len(data) >= length:
                break
        decryptor = self._cipher.decryptor()
        plain = decryptor.update(bytes(data[:length])) + decryptor.finalize()
        pos = 0
        for packet, (start, end) in zip(packets, spans):
            n = min(end - start, length - pos)
            if n <= 0:
                break
            packet[start : start + n] = plain[pos : pos + n]
            pos += n

    @staticmethod
    def _parse(packet: bytes, min_payload: int = 3) -> tuple[bool, int, int] | None:
        """Return (encrypted, payload start, payload end) of an RTP packet."""
        if len(packet) < 12 or packet[0] >> 6 != 2:
            return None
        offset = 12 + 4 * (packet[0] & 0x0F)
        encrypted = False
        if packet[0] & 0x10:
            if len(packet) < offset + 4:
                return None
            profile = int.from_bytes(packet[offset : offset + 2], "big")
            words = int.from_bytes(packet[offset + 2 : offset + 4], "big")
            encrypted = profile == ENCRYPTION_EXTENSION_PROFILE
            offset += 4 + 4 * words
        end = len(packet)
        if packet[0] & 0x20 and end > offset:
            end -= packet[-1]
        if end - offset < min_payload:
            return None
        return encrypted, offset, end

    def _fragment(self, payload: bytes) -> tuple[bool, bool, int] | None:
        """Return (start, end, body offset) of a fragmentation unit, None for others."""
        if self._h265:
            if (payload[0] >> 1) & 0x3F != 49:
                return None
            fu_header = payload[2]
            return bool(fu_header & 0x80), bool(fu_header & 0x40), 3
        if payload[0] & 0x1F != 28:
            return None
        fu_header = payload[1]
        return bool(fu_header & 0x80), bool(fu_header & 0x40), 2

    def _single_nal(self, payload: bytes) -> bool:
        if self._h265:
            return (payload[0] >> 1) & 0x3F < 48
        return 1 <= payload[0] & 0x1F <= 23


class AudioDecryptor:
    """Decrypt encrypted RTP packets of raw audio: whole blocks of the first 4096 bytes."""

    def __init__(self, key: bytes) -> None:
        self._cipher = Cipher(algorithms.AES(key), modes.ECB())

    def process(self, packet: bytes) -> list[bytes]:
        """Process one RTP packet, return the packets ready to be sent on."""
        parsed = NalDecryptor._parse(packet, min_payload=1)
        if parsed is None or not parsed[0]:
            return [packet]
        _, start, end = parsed
        length = min(end - start, ENCRYPTED_BYTES) // BLOCK * BLOCK
        if length <= 0:
            return [packet]
        decryptor = self._cipher.decryptor()
        buf = bytearray(packet)
        buf[start : start + length] = decryptor.update(packet[start : start + length]) + decryptor.finalize()
        return [bytes(buf)]


class _RtspMessage:
    """An RTSP request or response."""

    def __init__(self, first_line: str, headers: list[tuple[str, str]], body: bytes) -> None:
        self.first_line = first_line
        self.headers = headers
        self.body = body

    def get(self, name: str) -> str | None:
        name = name.lower()
        for key, value in self.headers:
            if key.lower() == name:
                return value
        return None

    def get_all(self, name: str) -> list[str]:
        name = name.lower()
        return [value for key, value in self.headers if key.lower() == name]

    def remove(self, name: str) -> None:
        name = name.lower()
        self.headers = [(k, v) for k, v in self.headers if k.lower() != name]

    def set(self, name: str, value: str) -> None:
        self.remove(name)
        self.headers.append((name, value))

    def encode(self) -> bytes:
        self.remove("Content-Length")
        if self.body:
            self.headers.append(("Content-Length", str(len(self.body))))
        head = "\r\n".join([self.first_line, *(f"{k}: {v}" for k, v in self.headers)])
        return head.encode("utf-8", "surrogateescape") + b"\r\n\r\n" + self.body


async def _read_message(reader: asyncio.StreamReader, first: bytes) -> _RtspMessage:
    """Read an RTSP message whose first byte was already read."""
    head = first
    while not head.endswith(b"\r\n\r\n"):
        if len(head) > MAX_HEADER_BYTES:
            raise ValueError("RTSP header too long")
        line = await reader.readline()
        if not line:
            raise ConnectionError("connection closed")
        head += line
        if head.endswith(b"\n\n"):  # bare LF line endings
            break
    lines = head.decode("utf-8", "surrogateescape").replace("\r\n", "\n").strip("\n").split("\n")
    headers = []
    for line in lines[1:]:
        key, sep, value = line.partition(":")
        if sep:
            headers.append((key.strip(), value.strip()))
    message = _RtspMessage(lines[0], headers, b"")
    length = int(message.get("Content-Length") or 0)
    if not 0 <= length <= MAX_BODY_BYTES:
        raise ValueError("RTSP body too long")
    if length:
        message.body = await reader.readexactly(length)
    return message


class EncryptedStreamRelay:
    """RTSP relay for one device that decrypts its encrypted video."""

    def __init__(self, host: str, port: int | str, username: str, password: str, verification_code: str) -> None:
        self._host = host
        self._port = int(port)
        self._username = username
        self._password = password
        self._key = verification_code_key(verification_code)
        # random credentials clients have to present, new at every start
        self._client_user = secrets.token_hex(8)
        self._client_password = secrets.token_hex(24)
        self._realm = "hikvision_next relay"
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task] = set()
        self.port: int | None = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def upstream_port(self) -> int:
        return self._port

    @property
    def upstream_base(self) -> str:
        host = f"[{self._host}]" if ":" in self._host else self._host
        return f"rtsp://{host}:{self._port}"

    @property
    def base(self) -> str:
        return f"rtsp://{RELAY_HOST}:{self.port}"

    def url(self, path: str) -> str:
        """Return the URL of the decrypted stream for a device stream path."""
        return f"rtsp://{self._client_user}:{self._client_password}@{RELAY_HOST}:{self.port}{path}"

    async def start(self) -> None:
        """Start listening on a random loopback port."""
        self._server = await asyncio.start_server(self._handle_client, RELAY_HOST, 0)
        self.port = self._server.sockets[0].getsockname()[1]
        _LOGGER.debug("Stream decryption relay for %s listening on port %s", self._host, self.port)

    async def stop(self) -> None:
        """Stop the relay and close all its connections."""
        if self._server:
            self._server.close()
            self._server = None
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        self._tasks.add(task)
        try:
            await _RelayConnection(self, reader, writer).run()
        except (asyncio.CancelledError, ConnectionError, asyncio.IncompleteReadError):
            pass
        except Exception as ex:  # noqa: BLE001
            _LOGGER.debug("Stream decryption relay connection error: %s", type(ex).__name__)
        finally:
            self._tasks.discard(task)
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    def check_client_auth(self, method: str, header: str | None, nonce: str) -> bool:
        """Validate a client's Digest Authorization header."""
        if not header or not header[:7].lower() == "digest ":
            return False
        params = _parse_auth_params(header[7:])
        if not secrets.compare_digest(params.get("username", ""), self._client_user):
            return False
        if params.get("realm") != self._realm or not secrets.compare_digest(params.get("nonce", ""), nonce):
            return False
        uri = params.get("uri", "")
        ha1 = _md5(f"{self._client_user}:{self._realm}:{self._client_password}")
        ha2 = _md5(f"{method}:{uri}")
        if params.get("qop"):
            expected = _md5(f"{ha1}:{nonce}:{params.get('nc', '')}:{params.get('cnonce', '')}:{params['qop']}:{ha2}")
        else:
            expected = _md5(f"{ha1}:{nonce}:{ha2}")
        return secrets.compare_digest(params.get("response", "").lower(), expected)

    def upstream_auth(self, challenge: str, method: str, uri: str, nc: int) -> str | None:
        """Return an Authorization header answering a device challenge."""
        scheme, _, rest = challenge.partition(" ")
        if scheme.lower() == "basic":
            token = base64.b64encode(f"{self._username}:{self._password}".encode()).decode()
            return f"Basic {token}"
        if scheme.lower() != "digest":
            return None
        params = _parse_auth_params(rest)
        realm, nonce = params.get("realm", ""), params.get("nonce", "")
        ha1 = _md5(f"{self._username}:{realm}:{self._password}")
        ha2 = _md5(f"{method}:{uri}")
        fields = [f'username="{self._username}"', f'realm="{realm}"', f'nonce="{nonce}"', f'uri="{uri}"']
        qop = params.get("qop")
        if qop and "auth" in [q.strip() for q in qop.split(",")]:
            cnonce = secrets.token_hex(8)
            ncv = f"{nc:08x}"
            response = _md5(f"{ha1}:{nonce}:{ncv}:{cnonce}:auth:{ha2}")
            fields += ["qop=auth", f"nc={ncv}", f'cnonce="{cnonce}"']
        else:
            response = _md5(f"{ha1}:{nonce}:{ha2}")
        fields.append(f'response="{response}"')
        if "opaque" in params:
            fields.append(f'opaque="{params["opaque"]}"')
        return "Digest " + ", ".join(fields)

    def challenge_header(self, nonce: str) -> str:
        return f'Digest realm="{self._realm}", nonce="{nonce}"'

    def key(self) -> bytes:
        return self._key


class _RelayConnection:
    """One client connection and its connection to the device."""

    def __init__(self, relay: EncryptedStreamRelay, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.relay = relay
        self.client_reader = reader
        self.client_writer = writer
        self.nonce = secrets.token_hex(16)
        self.auth_failures = 0
        self.up_reader: asyncio.StreamReader | None = None
        self.up_writer: asyncio.StreamWriter | None = None
        self.up_task: asyncio.Task | None = None
        self.up_cseq = 0
        self.nc = 0
        self.challenge: str | None = None
        # upstream CSeq -> (client CSeq, request, retried)
        self.pending: dict[int, tuple[str | None, _RtspMessage, bool]] = {}
        self.codecs: dict[int, str] = {}  # RTP payload type -> codec, from the SDP
        self.rtp_channels: set[int] = set()
        self.decryptors: dict[int, NalDecryptor | AudioDecryptor] = {}
        self.write_lock = asyncio.Lock()

    async def run(self) -> None:
        try:
            while True:
                first = await self.client_reader.read(1)
                if not first:
                    return
                if first == b"$":
                    header = await self.client_reader.readexactly(3)
                    data = await self.client_reader.readexactly(int.from_bytes(header[1:3], "big"))
                    if self.up_writer:  # RTCP receiver reports
                        self.up_writer.write(first + header + data)
                    continue
                request = await _read_message(self.client_reader, first)
                await self.handle_request(request)
        finally:
            if self.up_task:
                self.up_task.cancel()
                with suppress(BaseException):
                    await self.up_task
            if self.up_writer:
                self.up_writer.close()

    async def send_client(self, data: bytes) -> None:
        async with self.write_lock:
            self.client_writer.write(data)
            await self.client_writer.drain()

    async def reply(self, request: _RtspMessage, status: str, headers: list[tuple[str, str]] | None = None) -> None:
        response = _RtspMessage(f"RTSP/1.0 {status}", [], b"")
        if cseq := request.get("CSeq"):
            response.headers.append(("CSeq", cseq))
        response.headers += headers or []
        await self.send_client(response.encode())

    async def handle_request(self, request: _RtspMessage) -> None:
        parts = request.first_line.split()
        if len(parts) != 3 or not parts[2].startswith("RTSP/"):
            raise ValueError("bad RTSP request")
        method, url = parts[0].upper(), parts[1]

        if not self.relay.check_client_auth(method, request.get("Authorization"), self.nonce):
            self.auth_failures += 1
            if self.auth_failures > MAX_AUTH_FAILURES:
                raise ConnectionError("too many authentication failures")
            await self.reply(request, "401 Unauthorized", [("WWW-Authenticate", self.relay.challenge_header(self.nonce))])
            return

        if url != "*":
            path = urlsplit(url).path + (f"?{urlsplit(url).query}" if urlsplit(url).query else "")
            if not _PATH_RE.match(path):
                await self.reply(request, "404 Not Found")
                return
            url = self.relay.upstream_base + path

        if method == "SETUP":
            transport = request.get("Transport") or ""
            if "RTP/AVP/TCP" not in transport.upper() or not _INTERLEAVED_RE.search(transport):
                await self.reply(request, "461 Unsupported Transport")
                return

        request.first_line = f"{method} {url} RTSP/1.0"
        request.remove("Authorization")
        if not self.up_writer:
            self.up_reader, self.up_writer = await asyncio.wait_for(
                asyncio.open_connection(self.relay.host, self.relay.upstream_port), CONNECT_TIMEOUT
            )
            self.up_task = asyncio.create_task(self.read_upstream())
        self.send_upstream(request, request.get("CSeq"), retried=False)

    def send_upstream(self, request: _RtspMessage, client_cseq: str | None, retried: bool) -> None:
        self.up_cseq += 1
        request.set("CSeq", str(self.up_cseq))
        request.remove("Authorization")
        if self.challenge:
            method, url = request.first_line.split()[:2]
            self.nc += 1
            if auth := self.relay.upstream_auth(self.challenge, method, url, self.nc):
                request.headers.append(("Authorization", auth))
        self.pending[self.up_cseq] = (client_cseq, request, retried)
        self.up_writer.write(request.encode())

    async def read_upstream(self) -> None:
        try:
            while True:
                first = await self.up_reader.read(1)
                if not first:
                    break
                if first == b"$":
                    header = await self.up_reader.readexactly(3)
                    data = await self.up_reader.readexactly(int.from_bytes(header[1:3], "big"))
                    for packet in self.decrypt(header[0], data):
                        await self.send_client(b"$" + bytes([header[0]]) + len(packet).to_bytes(2, "big") + packet)
                    continue
                response = await _read_message(self.up_reader, first)
                await self.handle_response(response)
        except (ConnectionError, asyncio.IncompleteReadError, ValueError):
            pass
        finally:
            # device closed the connection: close the client connection too
            self.client_writer.close()

    def decrypt(self, channel: int, packet: bytes) -> list[bytes]:
        if channel not in self.rtp_channels or len(packet) < 12:
            return [packet]
        decryptor = self.decryptors.get(channel)
        if decryptor is None:
            payload_type = packet[1] & 0x7F
            codec = self.codecs.get(payload_type) or STATIC_PAYLOAD_TYPES.get(payload_type)
            if codec in (CODEC_H264, CODEC_H265):
                decryptor = NalDecryptor(self.relay.key(), codec)
            elif codec and codec.startswith(RAW_AUDIO_CODECS):
                decryptor = AudioDecryptor(self.relay.key())
            else:
                # e.g. AAC, whose encrypted layout is unknown: sent on as is
                return [packet]
            self.decryptors[channel] = decryptor
        return decryptor.process(packet)

    async def handle_response(self, response: _RtspMessage) -> None:
        try:
            cseq = int(response.get("CSeq") or -1)
        except ValueError:
            cseq = -1
        client_cseq, request, retried = self.pending.pop(cseq, (None, None, True))

        if response.first_line.split()[1:2] == ["401"] and request is not None and not retried:
            challenges = response.get_all("WWW-Authenticate")
            digest = [c for c in challenges if c.lower().startswith("digest")]
            if digest or challenges:
                self.challenge = (digest or challenges)[0]
                self.send_upstream(request, client_cseq, retried=True)
                return
        if response.first_line.split()[1:2] == ["401"]:
            _LOGGER.warning("Device %s rejected the integration's credentials for its RTSP stream", self.relay.host)
            response.remove("WWW-Authenticate")

        response.remove("CSeq")
        if client_cseq is not None:
            response.headers.insert(0, ("CSeq", client_cseq))

        # point URLs to the relay, so clients never talk to the device directly
        response.headers = [(k, self.rewrite(v)) for k, v in response.headers]
        if response.body:
            text = response.body.decode("utf-8", "surrogateescape")
            if request is not None and request.first_line.startswith("DESCRIBE"):
                self.codecs = {int(pt): codec.upper() for pt, codec in _RTPMAP_RE.findall(text)}
            response.body = self.rewrite(text).encode("utf-8", "surrogateescape")

        if request is not None and request.first_line.startswith("SETUP"):
            transport = response.get("Transport") or request.get("Transport") or ""
            if match := _INTERLEAVED_RE.search(transport):
                self.rtp_channels.add(int(match[1]))

        await self.send_client(response.encode())

    def rewrite(self, text: str) -> str:
        upstream = self.relay.upstream_base
        text = text.replace(upstream, self.relay.base)
        if self.relay.upstream_port == 554:
            host = upstream[len("rtsp://") :].rsplit(":", 1)[0]
            text = re.sub(rf"rtsp://{re.escape(host)}(?=[/\s\"]|$)", self.relay.base, text)
        return text
