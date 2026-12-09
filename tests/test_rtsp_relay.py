"""Tests for the stream decryption relay."""

import asyncio
import hashlib
import re

import pytest
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from custom_components.hikvision_next.rtsp_relay import (
    AudioDecryptor,
    CODEC_H264,
    CODEC_H265,
    EncryptedStreamRelay,
    NalDecryptor,
    verification_code_key,
)

CODE = "ABCDEF"
KEY = verification_code_key(CODE)
ENC_EXT = bytes.fromhex("4000000280060001 11210201".replace(" ", ""))


def encrypt_nal_body(body: bytes) -> bytes:
    """Encrypt like the device: whole blocks of the first 4096 bytes."""
    n = min(len(body), 4096) // 16 * 16
    enc = Cipher(algorithms.AES(KEY), modes.ECB()).encryptor()
    return enc.update(body[:n]) + enc.finalize() + body[n:]


def rtp(payload: bytes, seq: int, encrypted: bool, pad: int = 0) -> bytes:
    first = 0x80 | (0x10 if encrypted else 0) | (0x20 if pad else 0)
    header = bytes([first, 96]) + seq.to_bytes(2, "big") + bytes(8)
    padding = bytes(pad - 1) + bytes([pad]) if pad else b""
    return header + (ENC_EXT if encrypted else b"") + payload + padding


def h265_packets(nal: bytes, encrypted: bool, size: int = 1349) -> list[bytes]:
    """Packetize an H.265 NAL unit like the device."""
    if len(nal) <= size:
        return [rtp(nal, 0, encrypted)]
    nal_type = (nal[0] >> 1) & 0x3F
    indicator = bytes([(nal[0] & 0x81) | (49 << 1), nal[1]])
    body = nal[2:]
    chunks = [body[i : i + size] for i in range(0, len(body), size)]
    packets = []
    for i, chunk in enumerate(chunks):
        fu_header = nal_type | (0x80 if i == 0 else 0) | (0x40 if i == len(chunks) - 1 else 0)
        packets.append(rtp(indicator + bytes([fu_header]) + chunk, i, encrypted, pad=3 if i == len(chunks) - 1 else 0))
    return packets


def depacketize_h265(packets: list[bytes]) -> bytes:
    nal = bytearray()
    for p in packets:
        offset = 12 + (len(ENC_EXT) if p[0] & 0x10 else 0)
        payload = p[offset : len(p) - (p[-1] if p[0] & 0x20 else 0)]
        if (payload[0] >> 1) & 0x3F == 49:
            if payload[2] & 0x80:
                nal += bytes([(payload[0] & 0x81) | ((payload[2] & 0x3F) << 1), payload[1]])
            nal += payload[3:]
        else:
            nal += payload
    return bytes(nal)


@pytest.mark.parametrize("length", [5, 20, 1300, 4000, 4096, 4100, 20000])
def test_decrypt_h265(length: int) -> None:
    """Encrypted NAL units of any size decrypt to the original."""
    nal = bytes([19 << 1, 1]) + bytes((i * 7) & 0xFF for i in range(length))
    encrypted = nal[:2] + encrypt_nal_body(nal[2:])
    packets = h265_packets(encrypted, True)

    decryptor = NalDecryptor(KEY, CODEC_H265)
    out = [o for p in packets for o in decryptor.process(p)]

    assert [len(p) for p in out] == [len(p) for p in packets]
    assert depacketize_h265(out) == nal


def test_plain_packets_pass_unchanged() -> None:
    nal = bytes([1 << 1, 1]) + bytes(range(256)) * 20
    packets = h265_packets(nal, False)
    decryptor = NalDecryptor(KEY, CODEC_H265)
    assert [o for p in packets for o in decryptor.process(p)] == packets


def test_missed_start_passes_unchanged() -> None:
    """Fragments of a NAL unit whose start was missed can't be decrypted, they pass."""
    nal = bytes([19 << 1, 1]) + bytes(range(256)) * 20
    packets = h265_packets(nal[:2] + encrypt_nal_body(nal[2:]), True)[1:]
    decryptor = NalDecryptor(KEY, CODEC_H265)
    assert [o for p in packets for o in decryptor.process(p)] == packets


def test_decrypt_h264() -> None:
    nal = bytes([0x65]) + bytes((i * 3) & 0xFF for i in range(5000))
    body = encrypt_nal_body(nal[1:])
    chunks = [body[i : i + 1400] for i in range(0, len(body), 1400)]
    packets = [
        rtp(bytes([0x7C, 0x05 | (0x80 if i == 0 else 0) | (0x40 if i == len(chunks) - 1 else 0)]) + c, i, True)
        for i, c in enumerate(chunks)
    ]
    decryptor = NalDecryptor(KEY, CODEC_H264)
    out = [o for p in packets for o in decryptor.process(p)]
    assert b"".join(p[26:] for p in out) == nal[1:]  # RTP 12 + extension 12 + FU 2


def test_decrypt_audio() -> None:
    """PCMU payloads are encrypted whole blocks each, plain packets pass unchanged."""
    samples = bytes((i * 11) & 0xFF for i in range(325))
    packet = rtp(encrypt_nal_body(samples), 0, True, pad=2)
    out = AudioDecryptor(KEY).process(packet)
    assert len(out) == 1 and len(out[0]) == len(packet)
    assert out[0][24 : 24 + len(samples)] == samples
    plain = rtp(samples, 1, False)
    assert AudioDecryptor(KEY).process(plain) == [plain]


@pytest.mark.parametrize("code", ["", "12345678901234567", "kód"])
def test_invalid_verification_code(code: str) -> None:
    with pytest.raises(ValueError):
        verification_code_key(code)


class FakeDevice:
    """Minimal RTSP server that requires Digest auth, like Hikvision devices."""

    def __init__(self, packets: list[bytes]) -> None:
        self.packets = packets
        self.requests: list[str] = []
        self.server: asyncio.Server | None = None
        self.port = 0

    async def start(self) -> None:
        self.server = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def handle(self, reader, writer) -> None:
        base = f"rtsp://127.0.0.1:{self.port}"
        md5 = lambda s: hashlib.md5(s.encode()).hexdigest()  # noqa: E731
        try:
            while True:
                text = (await reader.readuntil(b"\r\n\r\n")).decode()
                line = text.split("\r\n")[0]
                headers = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in text.split("\r\n")[1:] if h)}
                method, uri = line.split()[:2]
                cseq = headers["cseq"]
                params = dict(re.findall(r'(\w+)="([^"]*)"', headers.get("authorization", "")))
                expected = md5(f"{md5('user:dev:secret')}:n1:{md5(f'{method}:{uri}')}")
                if params.get("response") != expected or params.get("uri") != uri:
                    writer.write(f'RTSP/1.0 401 Unauthorized\r\nCSeq: {cseq}\r\nWWW-Authenticate: Digest realm="dev", nonce="n1"\r\n\r\n'.encode())
                    continue
                self.requests.append(line)
                if method == "DESCRIBE":
                    sdp = f"v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H265/90000\r\na=control:{base}/Streaming/channels/101/trackID=1\r\n".encode()
                    writer.write(f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nContent-Base: {base}/Streaming/channels/101/\r\nContent-Length: {len(sdp)}\r\n\r\n".encode() + sdp)
                elif method == "SETUP":
                    writer.write(f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nSession: 1\r\nTransport: {headers['transport']}\r\n\r\n".encode())
                elif method == "PLAY":
                    writer.write(f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nSession: 1\r\n\r\n".encode())
                    for p in self.packets:
                        writer.write(b"$\x00" + len(p).to_bytes(2, "big") + p)
                else:
                    writer.write(f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\n\r\n".encode())
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass


class Client:
    """RTSP client answering the relay's Digest challenge."""

    def __init__(self, url: str) -> None:
        m = re.match(r"rtsp://([^:]+):([^@]+)@([^:]+):(\d+)", url)
        self.user, self.password, self.host, self.port = m[1], m[2], m[3], int(m[4])
        self.base = f"rtsp://{self.host}:{self.port}"
        self.cseq = 0
        self.challenge = None

    async def connect(self) -> None:
        self.reader, self.writer = await asyncio.open_connection(self.host, self.port)

    async def request(self, method: str, path: str, headers: str = "", password: str | None = None) -> tuple[str, dict, bytes]:
        md5 = lambda s: hashlib.md5(s.encode()).hexdigest()  # noqa: E731
        url = self.base + path
        for _ in range(2):
            self.cseq += 1
            auth = ""
            if self.challenge:
                realm, nonce = self.challenge
                ha1 = md5(f"{self.user}:{realm}:{password or self.password}")
                response = md5(f"{ha1}:{nonce}:{md5(f'{method}:{url}')}")
                auth = f'Authorization: Digest username="{self.user}", realm="{realm}", nonce="{nonce}", uri="{url}", response="{response}"\r\n'
            self.writer.write(f"{method} {url} RTSP/1.0\r\nCSeq: {self.cseq}\r\n{auth}{headers}\r\n".encode())
            status, hdrs, body = await self.read_response()
            if status == "401" and not auth:
                self.challenge = re.findall(r'(?:realm|nonce)="([^"]*)"', hdrs["www-authenticate"])
                continue
            return status, hdrs, body
        return status, hdrs, body

    async def read_response(self) -> tuple[str, dict, bytes]:
        text = (await self.reader.readuntil(b"\r\n\r\n")).decode()
        lines = text.split("\r\n")
        hdrs = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in lines[1:] if h)}
        body = await self.reader.readexactly(int(hdrs.get("content-length", 0)))
        return lines[0].split()[1], hdrs, body


async def test_relay(socket_enabled) -> None:
    """The relay authenticates clients, rewrites URLs and decrypts the video."""
    nal = bytes([19 << 1, 1]) + bytes((i * 5) & 0xFF for i in range(6000))
    device = FakeDevice(h265_packets(nal[:2] + encrypt_nal_body(nal[2:]), True))
    await device.start()
    relay = EncryptedStreamRelay("127.0.0.1", device.port, "user", "secret", CODE)
    await relay.start()
    try:
        url = relay.url("/Streaming/channels/101")
        assert url.startswith("rtsp://") and "@127.0.0.1:" in url
        assert "user" not in url.split("@")[0] and "secret" not in url

        # wrong relay password: refused without contacting the device
        client = Client(url)
        await client.connect()
        status, _, _ = await client.request("DESCRIBE", "/Streaming/channels/101", password="wrong")
        assert status == "401"
        assert device.requests == []

        client = Client(url)
        await client.connect()
        status, _, _ = await client.request("DESCRIBE", "/ISAPI/System/deviceInfo")
        assert status == "404"

        status, _, _ = await client.request("SETUP", "/Streaming/channels/101/trackID=1", "Transport: RTP/AVP;unicast;client_port=5000-5001\r\n")
        assert status == "461"

        status, hdrs, body = await client.request("DESCRIBE", "/Streaming/channels/101")
        assert status == "200"
        assert hdrs["content-base"] == f"{relay.base}/Streaming/channels/101/"
        assert f"a=control:{relay.base}/Streaming/channels/101/trackID=1" in body.decode()
        assert str(device.port) not in body.decode()

        status, _, _ = await client.request("SETUP", "/Streaming/channels/101/trackID=1", "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n")
        assert status == "200"
        status, _, _ = await client.request("PLAY", "/Streaming/channels/101", "Session: 1\r\n")
        assert status == "200"

        packets = []
        for _ in device.packets:
            header = await client.reader.readexactly(4)
            assert header[:2] == b"$\x00"
            packets.append(await client.reader.readexactly(int.from_bytes(header[2:], "big")))
        assert depacketize_h265(packets) == nal
        client.writer.close()
    finally:
        await relay.stop()
        device.server.close()
