from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from receiver.fpga_recognition import FPGARecognitionWorker
from recognition_store import RecognitionStore
from storage_layout import DATA_ROOT_ENV, DataVolume, configured_data_root, verify_postgres_disk


class StorageLayoutTests(TestCase):
    def test_default_and_explicit_mount(self):
        with patch.dict("os.environ", {DATA_ROOT_ENV: ""}):
            self.assertEqual(configured_data_root(), Path("/mnt/signal-data"))
        with patch.dict("os.environ", {DATA_ROOT_ENV: "/mnt/hdd16t"}):
            self.assertEqual(configured_data_root(), Path("/mnt/hdd16t"))

    def test_ordinary_system_directory_and_ram_mount_fail_before_writes(self):
        with TemporaryDirectory() as folder:
            path = Path(folder).resolve()
            with patch("storage_layout.sys.platform", "linux"):
                for source in (None, "tmpfs", "/dev/same-device"):
                    with self.subTest(source=source), patch("storage_layout._mounted_source", return_value=source):
                        with self.assertRaisesRegex(OSError, "未启用系统盘回退"):
                            DataVolume.open(Path("/").resolve() if source == "/dev/same-device" else path)
            self.assertFalse((path / "xdma").exists())

    def test_different_block_mount_gets_private_capture_directory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            original_stat = Path.stat

            def stat(path, *args, **kwargs):
                result = original_stat(path, *args, **kwargs)
                return SimpleNamespace(st_dev=result.st_dev ^ 1) if path == Path("/") else result

            with (patch("storage_layout.sys.platform", "linux"),
                  patch("storage_layout._mounted_source", return_value="/dev/data-disk"),
                  patch.object(Path, "stat", stat)):
                volume = DataVolume.open(root)
                self.assertEqual(volume.capture_directory(), root / "xdma")
                with self.assertRaisesRegex(OSError, "不在数据盘"):
                    volume.require_path(root.parent, "目录")
                with patch("storage_layout._backing_disks", return_value={"same-disk"}):
                    with self.assertRaisesRegex(OSError, "同一块物理硬盘"):
                        DataVolume.open(root)

    def test_postgres_checks_data_tablespace_and_wal(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            pgdata = root / "postgres"
            (pgdata / "pg_wal").mkdir(parents=True)
            tablespace = root / "space"
            tablespace.mkdir()
            volume = DataVolume(root, root.stat().st_dev)
            connection = MagicMock()
            cursor = connection.cursor.return_value.__enter__.return_value
            cursor.fetchone.return_value = (str(pgdata), "127.0.0.1", "127.0.0.1")
            cursor.fetchall.return_value = [(str(tablespace),)]
            verify_postgres_disk(connection, volume)
            cursor.fetchall.return_value = [(str(root.parent),)]
            with self.assertRaisesRegex(OSError, "表空间"):
                verify_postgres_disk(connection, volume)
            cursor.fetchone.return_value = (str(pgdata), "192.0.2.1", "192.0.2.2")
            with self.assertRaisesRegex(OSError, "远程 PostgreSQL"):
                verify_postgres_disk(connection, volume)

    def test_private_wal_device_is_read_without_allowing_system_disk(self):
        volume = DataVolume(Path("/mnt/data"), 99)
        path = volume.root / "pgdata" / "pg_wal"
        with (patch.object(Path, "resolve", side_effect=PermissionError()),
              patch("storage_layout.subprocess.check_output", return_value=b"99\n") as stat):
            self.assertEqual(volume.require_path(path, "WAL", inspect_as_root=True), path)
            self.assertEqual(stat.call_args.args[0], ["sudo", "-n", "stat", "-L", "-c", "%d", "--", str(path)])
            stat.return_value = b"17\n"
            with self.assertRaisesRegex(OSError, "WAL不在数据盘"):
                volume.require_path(path, "WAL", inspect_as_root=True)

    def test_database_rejects_system_path_before_creating_schema(self):
        connection = MagicMock()
        driver = SimpleNamespace(connect=Mock(return_value=connection),
                                 errors=SimpleNamespace(InsufficientPrivilege=type("Denied", (Exception,), {})))
        extras = SimpleNamespace(RealDictCursor=object())
        with (patch.dict("sys.modules", {"psycopg2": driver, "psycopg2.extras": extras}),
              patch("recognition_store.verify_postgres_disk", side_effect=OSError("拒绝写入")),
              patch("recognition_store._PostgreSQLRecognitionStore._create_schema") as schema):
            with self.assertRaisesRegex(OSError, "拒绝写入"):
                RecognitionStore("postgresql://127.0.0.1/test", data_volume=object())
            schema.assert_not_called()
            connection.close.assert_called_once()

    def test_missing_mount_prevents_database_and_xdma_start(self):
        worker = FPGARecognitionWorker(Mock(), SimpleNamespace(data_root=Path("/mnt/data")))
        reasons = []
        worker.stopped.connect(reasons.append)
        with (patch("receiver.fpga_recognition.DataVolume.open", side_effect=OSError("数据盘未挂载")),
              patch("receiver.fpga_recognition.RecognitionStore") as store,
              patch("receiver.fpga_recognition.XdmaCapture") as capture):
            worker._run()
            store.assert_not_called()
            capture.assert_not_called()
        self.assertEqual(reasons, ["数据盘未挂载"])
