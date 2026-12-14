param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\dist')
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$outputRoot = [System.IO.Path]::GetFullPath($OutputDirectory)
$packageName = 'signal-monitor-linux'
$archive = Join-Path $outputRoot "$packageName.tar.gz"

New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null
$buildRoot = Join-Path (Resolve-Path -LiteralPath $outputRoot).Path ('.package-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $buildRoot | Out-Null
$staging = Join-Path $buildRoot $packageName
$temporaryArchive = Join-Path $buildRoot "$packageName.tar.gz"

try {
New-Item -ItemType Directory -Path $staging | Out-Null
# Ship application sources, receiver config, and the explicitly supplied
# recorder binary. The local file replay test page is not part of the app.
# Model weights, data, results, and libraries stay external.
Get-ChildItem -LiteralPath $projectRoot -File -Filter '*.py' |
    Copy-Item -Destination $staging
New-Item -ItemType Directory -Path (Join-Path $staging 'receiver') | Out-Null
Get-ChildItem -LiteralPath (Join-Path $projectRoot 'receiver') -File |
    Where-Object { $_.Extension -in '.py', '.ini' -and $_.Name -ne 'file_replay.py' } |
    Copy-Item -Destination (Join-Path $staging 'receiver')
Copy-Item -LiteralPath (Join-Path $projectRoot 'receiver\assets') -Destination (Join-Path $staging 'receiver') -Recurse
Copy-Item -LiteralPath (Join-Path $projectRoot 'webui') -Destination $staging -Recurse
Copy-Item -LiteralPath (Join-Path $projectRoot 'rec_fifo_128ch') -Destination $staging

$launcher = @'
#!/usr/bin/env sh
set -eu
APP_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$APP_DIR/main.py" "$@"
'@
[System.IO.File]::WriteAllText((Join-Path $staging 'run.sh'), ($launcher -replace "`r`n", "`n") + "`n")

@'
# Signal Monitor for Linux

This package contains the application and the supplied Linux x86-64
`rec_fifo_128ch` executable. It excludes model weights, `data/`, recognition
records, Python, drivers, and third-party libraries.

## Dedicated data disk (both editions)

Mount the dedicated 16 TB disk at `/mnt/signal-data`, or set
`SIGNAL_MONITOR_DATA_ROOT` to its actual absolute mount point. The path must
be a mounted local block filesystem separate from the system-root filesystem,
not just a directory. Use a mount path without spaces. Verify the mount with
`findmnt --mountpoint /mnt/signal-data` before preparing its directories.
Provide a writable `xdma/` subdirectory for the user running Signal Monitor.
Temporary IQ files live in per-session directories under `xdma/`; there is
no fallback to `/tmp`.

Recognition records and historical IQ are stored in PostgreSQL. Configure
the local PostgreSQL instance's data directory, WAL and any custom
tablespaces on that same disk. Recognition checks those locations before it
creates tables or saves IQ; it stops if storage cannot be verified. The
check uses read-only `sudo -n stat` if PGDATA permissions require it.
Do not change PGDATA permissions to make the check pass. The application
does not move existing data, format disks, or change mount settings.
Back up and migrate an existing database separately, keeping its original
data and configuration until the destination has been verified.

## Browser edition (B/S)

Run the service on the Linux host that has the receiver network, FPGA,
XDMA, model files and database connection. Do not start the desktop edition
while the browser edition is using the same hardware.

1. Copy trusted model weights (for example, `best.pt`) to `models/` beside
   `web_monitor.py`, or set `--model-dir` to an existing server directory.
2. Configure the same receiver and PostgreSQL settings as the desktop edition.
   The service reads `results/postgresql.json` or the
   `SIGNAL_MONITOR_DATABASE_URL` environment variable. Keep credentials on the server.
   Receiver addresses default to `receiver/MRConfig.ini` and can be overridden
   with `--receiver-ip` and `--receiver-local-ip`.
3. Run `sudo -v` in the Linux terminal for XDMA, then run
   `python3 web_monitor.py` from the same terminal.
4. Open `http://127.0.0.1:8765` on the Linux host and use the fixed local
   password. The terminal does not display it. Connect a spectrum source,
   apply frequency settings, then use the “信号识别” tab to start recognition.

For LAN access, set `SIGNAL_MONITOR_WEB_TOKEN` to a strong, unique value of
at least 16 non-space ASCII characters and start with
`python3 web_monitor.py --listen 0.0.0.0`. Open `http://<Linux-IP>:8765`
from a client browser. Plain HTTP is for a trusted LAN only; use a protected
connection or an HTTPS reverse proxy for other networks. Always configure a
strong password before forwarding or proxying the local service. Clients share one
live task, but can browse historical records independently. See
`python3 web_monitor.py --help` for network options.

## Desktop edition (C/S)

On the target Linux computer, where Python 3, PyQt6, NumPy, and pyqtgraph are
already installed, run:

```sh
./run.sh
```

Or run `python3 main.py` directly.

For live recognition, connect the RF receiver in “参数配置 → 接收机配置”.
Set the receiver center frequency and span under “监视任务”, then use the
“信号识别” tab. “导入模型…” selects a trusted local PyTorch weights file and
remembers its path. You can also separately place the weights at
`models/best_resnet_openset.pth` under the application directory for automatic
selection. Recognition starts directly with fixed settings: commands to
`192.168.5.20:1234`, ACKs from that port and listened for on `0.0.0.0:8080`,
and temporary IQ under the configured data disk. The bundled `rec_fifo_128ch` always runs in
P2P mode (1) with `sudo -n`. It needs the board driver, `libQT_Board.so.2`, `libgdrapi.so.2`,
and the CUDA 12 runtime installed on the server. Stop other
FPGA UDP clients and XDMA recorders before starting. In receiver mode,
RF receiver FFM supplies the spectrum and a separate KU115 UDP session is
used only for task control. Alternatively connect “参数配置 → FPGA UDP 频谱…”
to detect from the FPGA's own spectrum. Set the FPGA's actual RF center
frequency and span in “监视任务”. Both editions configure and start fixed-frequency
measurement over the receiver TCP connection on subscription and after applying
frequency settings. The FPGA supplies the displayed spectrum. If the receiver is
off or reports a different band, the trace shows frequency offsets around zero.
The application retries automatically while subscribed and reapplies the most
recent settings when the receiver returns. RF identification is enabled after
the receiver confirms the band. Disconnecting ends these retries.
This mode reuses the spectrum subscription for task
commands and acknowledgements, including while the display is frozen.
Both modes acquire IQ via XDMA and use the configured model and PostgreSQL.
After the FPGA acknowledges each batch, the application waits up to 1200
seconds for its complete 4 MiB IQ frames. It proceeds as soon as they arrive.

The model import also accepts V6 closed-set `best.pt` (TF224 input). Install
SciPy and Matplotlib in the server's existing Python environment for V6.
It uses the actual XDMA IQ sample rate, one image per 28,800 complex points,
and maps the 20 network outputs to 14 business classes. The entire original
IQ record remains available for replay, including any short final remainder.

Recognition defaults to automatic detection, repeated once per complete
spectrum from the active input. If a detected band is wider than 6.25 MHz,
the FPGA IQ task requests 62.5 MHz at the measured center. The measured
bandwidth remains the basis of filtering and display. A signal wider than
62.5 MHz is only partially captured. Manual tasks keep their entered bandwidth.
For a fine spectrum it waits for three distinct
complete snapshots after each resume. It uses their per-bin median over the full
409.6 MHz stitched spectrum, compensates the response shared by quiet subbands,
then estimates the noise and detects signals across seams. The display and
eligible target centres are limited to the monitoring span. Coarse spectrum and receiver
detection are unchanged. “指定信号（循环）” repeatedly dispatches the same list of center
frequencies and bandwidths in MHz until stopped, without automatic detection.
Monitoring stays live while the fixed list runs. CSV imports
use the header `center_mhz,bandwidth_mhz`. Targets must fit the configured RF
band and FPGA constraints.

The “数据回放” menu opens a read-only history page. Search by time and
frequency and load a record to play the spectrum of its saved continuous IQ.
The initial “整段峰值” view shows max hold over the saved IQ, so brief bursts
are visible even when the first frame contains only noise. Playback and the
timeline show individual 10 ms frames without peak hold.
Search and IQ loading run in the background with a progress indicator.
“下载选中 IQ” exports the entire selected IQ record as 16-bit PCM WAV:
channel 0 is I, channel 1 is Q, and the header retains the actual sample rate.
Zoom and pan stay inside the frequency coverage. “自动调整” fits the reference
level without changing the frequency view or grid intervals; double-click
the spectrum to restore the full frequency view. Receiver levels are shown
in dBm; stored IQ replay shows relative power in dBFS/bin.
The history records the model filename and SHA-256 for each session.

Each recognition session starts the recorder only once. It keeps running
through batch and spectrum changes; the board is disabled between batches.
Tasks fill compatible batches first, within the board's 126 narrow + 2 wide
slots and hardware rate limits. Rate differences alone no longer split
batches. A 512 MiB planning budget bounds estimated extra writes due to the
rate difference while waiting for the slowest lane (up to two IQ blocks
on a reused channel); it is not a runtime disk usage limit.
The application uses one file per physical IQ frame, tracks file indices,
and removes only its own completed temporary IQ files after use. A bounded
tail from an already-disabled previous batch is excluded from recognition;
unexpected channels and persistent late traffic are still reported.

Run `sudo -v` in the Linux terminal, then run `./run.sh` from the same terminal.
The application does not collect or save a sudo password.

Use “显示识别标记” to show or hide the spectrum overlays without changing the
signal list. Click an identified band to select its row in the signal list.
“检测门限” defaults to 10 dB above the estimated local background, not an
absolute FFT level. On FPGA fine spectrum, occupied regions are grouped
before the threshold check. The broadband gate compares matched upper-envelope
statistics for the signal and local noise, so gaps in the median trace do
not force the strongest inner patch to become a narrow task. Peaks inside a rejected broadband region are not
reported as separate narrow signals. For receiver and FPGA coarse spectrum
the configurable gate continues to apply to narrowband targets. “应用” hides
out-of-range automatic results from the table and markers immediately, and sets
the limits and threshold for the next recognition round. The raw trace is unchanged.
'@ | Set-Content -LiteralPath (Join-Path $staging 'README.md') -NoNewline -Encoding utf8

& python (Join-Path $PSScriptRoot 'build_linux_archive.py') $staging $temporaryArchive
if ($LASTEXITCODE -ne 0) { throw 'failed to create Linux deployment archive' }
[System.IO.File]::Move($temporaryArchive, $archive, $true)
}
finally {
    $resolvedBuild = (Resolve-Path -LiteralPath $buildRoot).Path
    if ($resolvedBuild -eq $buildRoot -and
        (Split-Path -Parent $resolvedBuild) -eq (Resolve-Path -LiteralPath $outputRoot).Path) {
        Remove-Item -LiteralPath $resolvedBuild -Recurse -Force
    }
}

Get-Item -LiteralPath $archive
