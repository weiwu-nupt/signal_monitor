"""Keep live IQ and the local recognition database on the configured data disk."""
from dataclasses import dataclass
from ipaddress import ip_address
import os
from pathlib import Path
import re
import stat
import subprocess
import sys


DATA_ROOT_ENV = "SIGNAL_MONITOR_DATA_ROOT"
DEFAULT_DATA_ROOT = Path("/mnt/signal-data")


def configured_data_root():
    return Path(os.environ.get(DATA_ROOT_ENV) or DEFAULT_DATA_ROOT)


def _decode_mount_field(field):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), field)


def _mounted_source(path):
    """Find an explicit Linux mount and return its backing source."""
    source = None
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as stream:
        for line in stream:
            mount, _, fs = line.partition(" - ")
            fields, filesystem = mount.split(), fs.split()
            if len(fields) >= 5 and len(filesystem) >= 2 and _decode_mount_field(fields[4]) == str(path):
                source = _decode_mount_field(filesystem[1])
    return source


def _backing_disks(source):
    """Resolve Linux partitions, device mapper and RAID to backing block disks."""
    if not source or not source.startswith("/dev/"):
        return set()
    seen, disks = set(), set()

    def visit(link):
        node = link.resolve(strict=True)
        if node in seen:
            return
        seen.add(node)
        slaves_dir = node / "slaves"
        slaves = list(slaves_dir.iterdir()) if slaves_dir.is_dir() else []
        if slaves:
            for slave in slaves:
                visit(slave)
        else:
            disks.add(node.parent if (node / "partition").is_file() else node)

    try:
        device = os.stat(source)
        if stat.S_ISBLK(device.st_mode):
            visit(Path("/sys/dev/block") / f"{os.major(device.st_rdev)}:{os.minor(device.st_rdev)}")
    except OSError:
        pass  # Some mount namespaces do not expose the backing block tree.
    return disks


@dataclass(frozen=True)
class DataVolume:
    root: Path
    device: int

    @classmethod
    def open(cls, path):
        if not sys.platform.startswith("linux"):
            raise OSError("实时采集数据盘检查需要 Linux")
        path = Path(path)
        if not path.is_absolute():
            raise ValueError(f"{DATA_ROOT_ENV} 必须是数据盘的绝对挂载路径")
        try:
            root = path.resolve(strict=True)
            device = root.stat().st_dev
            source = _mounted_source(root)
        except OSError as error:
            raise OSError(f"数据盘未挂载或不可访问：{path}；未启用系统盘回退") from error
        system = Path("/")
        if not root.is_dir() or device == system.stat().st_dev or not source or not source.startswith("/dev/"):
            raise OSError(f"数据目录不是独立块设备的挂载点：{root}；未启用系统盘回退")
        if _backing_disks(source) & _backing_disks(_mounted_source(system)):
            raise OSError(f"数据盘与系统分区使用同一块物理硬盘：{root}；拒绝写入")
        return cls(root, device)

    def require_path(self, path, description, *, inspect_as_root=False):
        """Reject symlinks or nested mounts that lead outside the selected disk."""
        try:
            resolved = Path(path).resolve(strict=True)
            if resolved.is_relative_to(self.root) and resolved.stat().st_dev == self.device:
                return resolved
        except PermissionError as error:
            if inspect_as_root:
                # PostgreSQL normally keeps PGDATA private. Read only the
                # device number of the resolved path; never relax its mode.
                try:
                    device = int(subprocess.check_output(
                        ["sudo", "-n", "stat", "-L", "-c", "%d", "--", str(path)],
                        stderr=subprocess.DEVNULL, timeout=5))
                except (OSError, subprocess.SubprocessError, ValueError) as inspect_error:
                    raise OSError(f"无法验证{description}位于数据盘：{path}；请先在启动软件的终端运行 sudo -v") from inspect_error
                if device == self.device:
                    return Path(path)
            else:
                raise OSError(f"无法验证{description}位于数据盘 {self.root}：{path}") from error
        except OSError as error:
            raise OSError(f"无法验证{description}位于数据盘 {self.root}：{path}") from error
        raise OSError(f"{description}不在数据盘 {self.root}：{path}；拒绝写入")

    def capture_directory(self):
        self.require_path(self.root, "数据盘挂载点")
        directory = self.root / "xdma"
        if directory.is_symlink():
            raise OSError(f"XDMA 目录不能是符号链接：{directory}")
        try:
            directory.mkdir(mode=0o700, exist_ok=True)
        except OSError as error:
            raise OSError(f"无法创建 XDMA 目录；请在已挂载的数据盘上准备可写目录：{directory}") from error
        directory = self.require_path(directory, "XDMA 临时目录")
        if not directory.is_dir():
            raise OSError(f"XDMA 临时目录无效：{directory}")
        return directory


def verify_postgres_disk(connection, volume):
    """Validate the local cluster before any recognition schema/data writes."""
    with connection, connection.cursor() as cursor:
        cursor.execute("""SELECT current_setting('data_directory'),
                                 host(inet_server_addr()), host(inet_client_addr())""")
        data, server, client = cursor.fetchone()
        if any(address is not None and not ip_address(address).is_loopback for address in (server, client)):
            raise OSError("无法验证远程 PostgreSQL 的磁盘；实时识别须连接本机数据库")
        pgdata = volume.require_path(data, "PostgreSQL 数据目录", inspect_as_root=True)
        cursor.execute("SELECT pg_tablespace_location(oid) FROM pg_tablespace WHERE spcname NOT IN ('pg_default','pg_global')")
        for (location,) in cursor.fetchall():
            volume.require_path(location, "PostgreSQL 表空间", inspect_as_root=True)
        volume.require_path(pgdata / "pg_wal", "PostgreSQL WAL 目录", inspect_as_root=True)
