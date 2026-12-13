$root = Split-Path -Parent $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $env:TEMP 'preisradar-uv-cache'
$env:PYTHONIOENCODING = 'utf-8'
uv run python (Join-Path $PSScriptRoot 'build_model_card.py')
if ($LASTEXITCODE -ne 0) { throw 'Model Card DOCX build failed.' }
uv run python (Join-Path $PSScriptRoot 'build_model_card_html.py')
if ($LASTEXITCODE -ne 0) { throw 'Model Card HTML build failed.' }
$edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
$html = (Join-Path $PSScriptRoot 'ModelCard.html').Replace('\', '/')
$pdf = Join-Path $PSScriptRoot 'ModelCard.pdf'
$profile = Join-Path $env:TEMP ('preisradar-edge-' + [guid]::NewGuid().ToString())
& $edge --headless=new --disable-gpu --disable-extensions --no-sandbox --no-pdf-header-footer "--user-data-dir=$profile" "--print-to-pdf=$pdf" "file:///$html"
if (-not (Test-Path $pdf)) { throw 'Model Card PDF export failed.' }
Get-Item (Join-Path $PSScriptRoot 'ModelCard.docx'), $pdf | Select-Object Name, Length
