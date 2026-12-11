"""Loopback-only browser interface for the frozen portable model."""
import argparse
import io
from hashlib import sha256
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .portable import PortableModel

OBSERVATION_KEYS = {"observed", "sensor_ids", "coordinates", "times"}
LIMIT = 2_000_000


def load_observations(raw):
    """Read bounded JSON or NPZ without filesystem extraction."""
    if len(raw) > LIMIT:
        raise ValueError("Observation file exceeds 2 MB")
    if raw.startswith(b"PK"):
        with ZipFile(io.BytesIO(raw)) as archive:
            if ({f.filename for f in archive.infolist()} != {f"{k}.npy" for k in OBSERVATION_KEYS}
                    or len(archive.infolist()) != 4
                    or sum(f.file_size for f in archive.infolist()) > LIMIT):
                raise ValueError("Unexpected arrays or expanded NPZ size")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            return {k: archive[k] for k in OBSERVATION_KEYS}
    record = json.loads(raw)
    if not isinstance(record, dict) or set(record) != OBSERVATION_KEYS:
        raise ValueError("Provide observed, sensor_ids, coordinates and times")
    return {k: np.asarray(v) for k, v in record.items()}


def diagnostics(mean, times):
    """Mean trace diagnostics, not statistics of stochastic draws."""
    time64 = times.astype(np.float64)
    dt = np.mean(np.diff(time64))
    if not np.allclose(np.diff(time64), dt, rtol=2e-4, atol=1e-8):
        raise ValueError("PSD requires a uniform time grid")
    centered = mean - mean.mean(axis=1, keepdims=True)
    n = len(times)
    window = np.hanning(n)
    power = dt * np.abs(np.fft.rfft(centered * window, axis=1))**2 / np.sum(window**2)
    power[:, 1:-1] *= 2
    centered_energy = np.sum(centered**2, axis=1)
    acov = np.fft.irfft(np.abs(np.fft.rfft(centered, n=2*n, axis=1))**2,
                        n=2*n, axis=1)[:, :65]
    acf = np.zeros_like(acov)
    np.divide(acov, centered_energy[:, None], out=acf, where=centered_energy[:, None] > 0)
    denom = np.sqrt(centered_energy[:, None] * centered_energy)
    corr = np.zeros_like(denom)
    np.divide(np.einsum("it,jt->ij", centered, centered), denom, out=corr, where=denom > 0)
    return dict(frequency_hz=np.fft.rfftfreq(n, dt), psd=power, acf=acf, correlation=corr)


def predict(model, raw, seed, pairs):
    result = model.reconstruct(**load_observations(raw), seed=seed, pairs=pairs)
    return (result | diagnostics(result["mean"], result["times"])
            | {"input_sha256": np.asarray(sha256(raw).hexdigest())})


def make_server(model, port=8766, example=None):
    """Serve only the packaged UI and local predictions. Uploaded bytes stay in memory."""
    assets = files("windvision")
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def reply(self, status, payload, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def local(self):
            expected = f"127.0.0.1:{self.server.server_port}"
            return (self.headers.get("Host") == expected and
                    self.headers.get("Origin") in (None, f"http://{expected}"))

        def do_GET(self):
            if not self.local():
                return self.reply(403, b"Local origin required", "text/plain")
            if self.path == "/" or self.path == "/app.js":
                file, kind = ("app.html", "text/html") if self.path == "/" else (
                    "app.js", "text/javascript")
                return self.reply(200, assets.joinpath(file).read_bytes(), kind)
            if self.path == "/app.css":
                return self.reply(200, assets.joinpath("app.css").read_bytes(), "text/css")
            if self.path == "/example" and example is not None:
                return self.reply(200, example, "application/octet-stream")
            return self.reply(404, b"Not found", "text/plain")

        def do_POST(self):
            if not self.local():
                return self.reply(403, b"Local origin required", "text/plain")
            from urllib.parse import parse_qs, urlsplit
            target = urlsplit(self.path)
            if target.path not in ("/predict", "/download"):
                return self.reply(404, b"Not found", "text/plain")
            if self.headers.get("Content-Type") != "application/octet-stream":
                return self.reply(415, b"Use application/octet-stream", "text/plain")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= LIMIT:
                    raise ValueError("Upload must be between one byte and 2 MB")
                params = parse_qs(target.query)
                seed = int(params.get("seed", ["490701"])[0])
                pairs = int(params.get("pairs", ["4"])[0])
                if not 0 <= pairs <= 8:
                    raise ValueError("App supports 0 to 8 antithetic pairs")
                result = predict(model, self.rfile.read(size), seed, pairs)
                if target.path == "/download":
                    stream = io.BytesIO()
                    np.savez_compressed(stream, **result)
                    return self.reply(200, stream.getvalue(), "application/octet-stream")
                payload = json.dumps({k: v.tolist() for k, v in result.items()},
                                     allow_nan=False).encode()
            except (ValueError, TypeError, KeyError, OverflowError, BadZipFile, OSError) as exc:
                return self.reply(400, str(exc).encode(), "text/plain")
            self.reply(200, payload, "application/json")
    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--port", default=8766, type=int)
    parser.add_argument("--example", type=Path)
    args = parser.parse_args()
    example = args.example.read_bytes() if args.example else None
    if example is not None:
        load_observations(example)
    with make_server(PortableModel.load(args.bundle), args.port, example) as server:
        print(f"Wind VISION local inference at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
