"""Write a Linux tarball with Unix execute bits even from a Windows host."""
from pathlib import Path, PurePosixPath
import sys
import tarfile


def release_permissions(member):
    executable = PurePosixPath(member.name).name in {"run.sh", "rec_fifo_128ch"}
    member.mode = 0o755 if member.isdir() or (member.isfile() and executable) else 0o644
    return member


if __name__ == "__main__":
    source, archive = map(Path, sys.argv[1:])
    with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT) as output:
        output.add(source, arcname=source.name, filter=release_permissions)
