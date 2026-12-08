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
and temporary IQ under `/tmp`. The bundled `rec_fifo_128ch` always runs in
P2P mode (1) with `sudo -n`. It needs the board driver, `libQT_Board.so.2`, `libgdrapi.so.2`,
and the CUDA 12 runtime installed on the server. Stop other
FPGA UDP clients and XDMA recorders before starting. In receiver mode,
RF receiver FFM supplies the spectrum and a separate KU115 UDP session is
used only for task control. Alternatively connect “参数配置 → FPGA UDP 频谱…”
to detect from the FPGA's own spectrum. Set the FPGA's actual RF center
frequency and span in “监视任务”; this translates the baseband spectrum to
absolute RF frequencies. This mode reuses the spectrum subscription for task
commands and acknowledgements, including while the display is frozen.
Both modes acquire IQ via XDMA and use the configured model and PostgreSQL.
After the FPGA acknowledges each batch, the application waits up to 180
seconds for its complete 4 MiB IQ frames. It proceeds as soon as they arrive.

The model import also accepts V6 closed-set `best.pt` (TF224 input). Install
SciPy and Matplotlib in the server's existing Python environment for V6.
It uses the actual XDMA IQ sample rate, one image per 28,800 complex points,
and maps the 20 network outputs to 14 business classes. The entire original
IQ record remains available for replay, including any short final remainder.

Recognition defaults to automatic detection, repeated once per complete
spectrum from the active input. FPGA UDP automatic recognition skips
candidates wider than 62.5 MHz. “指定信号（循环）” repeatedly dispatches the same list of center
frequencies and bandwidths in MHz until stopped, without automatic detection.
Monitoring stays live while the fixed list runs. CSV imports
use the header `center_mhz,bandwidth_mhz`. Targets must fit the configured RF
band and FPGA constraints.

The “数据回放” menu opens a read-only history page. Search by time and
frequency and load a record to play the spectrum of its saved continuous IQ.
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
The application uses one file per physical IQ frame, tracks file indices,
and removes only its own completed temporary IQ files after use. A bounded
tail from an already-disabled previous batch is excluded from recognition;
unexpected channels and persistent late traffic are still reported.

Run `sudo -v` in the Linux terminal, then run `./run.sh` from the same terminal.
The application does not collect or save a sudo password.

Use “显示识别标记” to show or hide the spectrum overlays without changing the
signal list. Click an identified band to select its row in the signal list.
“窄带门限” is the required peak level above the local noise floor for
narrowband signals. It defaults to 10 dB. Live detection also checks nearby
background bins and joins closely spaced narrow peaks only if most of the
valley remains above the noise floor. “中心忽略 ±kHz” excludes narrowband
signals fully inside the selected center-frequency guard (default ±300 kHz,
0 disables it). “应用过滤” takes effect from the next spectrum.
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
