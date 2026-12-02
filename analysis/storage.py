"""Read and publish content-addressed analysis inputs without editing the originals."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import re

from evaluation.common import canonical, digest_bytes, strict_json

HEX = re.compile(r"[0-9a-f]{64}")
ATTEMPT = re.compile(r"a[0-9]{4,}")


def checked(value, pattern=HEX):
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"invalid artifact identifier: {value!r}")
    return value


def inside(root, relative):
    relative = Path(relative)
    target = root / relative
    if (relative.is_absolute() or relative.drive or ".." in relative.parts
            or not target.resolve().is_relative_to(root.resolve())):
        raise ValueError(f"artifact path escapes input root: {relative}")
    return target


def file_hash(path):
    with path.open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


class Inputs:
    def __init__(self, roots):
        self.roots = {name: Path(root).resolve() for name, root in roots.items()}
        self.references = {}
        self.paths = {}

    def reference(self, root, path, expected=None, *, content=None):
        target = inside(self.roots[root], path)
        key = (root, Path(path).as_posix())
        if key in self.paths:
            identifier = self.paths[key]
            if expected is not None and identifier != expected:
                raise ValueError(f"inconsistent reference digest: {path}")
            if content and "content" not in self.references[identifier]:
                self.references[identifier] = {"root": root, "path": key[1], "content": content,
                                               "bytes": target.stat().st_size}
            return identifier
        actual = file_hash(target)
        if expected is not None and actual != checked(expected):
            raise ValueError(f"artifact digest mismatch: {path}")
        self.paths[key] = actual
        reference = {"root": root, "path": key[1], "bytes": target.stat().st_size}
        if content:
            reference["content"] = content
        if actual not in self.references or content and "content" not in self.references[actual]:
            self.references[actual] = reference
        return actual

    def json(self, root, path, expected=None, *, content=None):
        key = self.reference(root, path, expected, content=content)
        data = inside(self.roots[root], path).read_bytes()
        if digest_bytes(data) != key:
            raise ValueError(f"artifact changed during analysis: {path}")
        return strict_json(data), key

    def rows(self, root, path, expected=None, *, content=None):
        key = self.reference(root, path, expected, content=content)
        digest = sha256()
        with inside(self.roots[root], path).open("rb") as stream:
            for index, line in enumerate(stream, 1):
                digest.update(line)
                if line.strip():
                    yield index, strict_json(line)
        if digest.hexdigest() != key:
            raise ValueError(f"artifact changed during analysis: {path}")

    def verify(self):
        for (root, path), expected in self.paths.items():
            if file_hash(inside(self.roots[root], path)) != expected:
                raise ValueError(f"artifact changed during analysis: {path}")


def check_output(output, roots):
    """Allow derived directories beside artifacts and protect input trees from publication."""
    output = output.resolve()
    for name, root in roots.items():
        root = root.resolve()
        if root.is_relative_to(output):
            raise ValueError(f"output overlaps {name} input root")
        if output.is_relative_to(root):
            relative = output.relative_to(root)
            if name != "experiment" or relative.parts[0] not in {"analysis", "reports"}:
                raise ValueError(f"output overlaps {name} input artifacts")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(value) + b"\n")


def write_rows(path, rows):
    with path.open("wb") as stream:
        for row in rows:
            stream.write(canonical(row) + b"\n")


@contextmanager
def publish(output):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".minibench-", dir=output.parent) as tmp:
        staged = Path(tmp) / "output"
        staged.mkdir()
        yield staged
        if not output.exists():
            staged.rename(output)
            return
        actual = {p.relative_to(output): file_hash(p) for p in output.rglob("*") if p.is_file()}
        expected = {p.relative_to(staged): file_hash(p) for p in staged.rglob("*") if p.is_file()}
        if actual != expected:
            raise ValueError(f"output already exists with different artifacts: {output}")
