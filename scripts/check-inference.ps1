# Replay the frozen chat-v1 validation split through the actual chat executable.
# Each iteration starts a fresh process. Run from the repository root after a release build.
param(
    [switch]$FeaturesOnly,
    [switch]$IncludeGpu,
    [ValidateRange(1, 3)][int]$Runs = 1
)
$ErrorActionPreference = 'Stop'
# Inspect the resolved dependency graph. Another dependency can re-enable
# Burn's autotune feature even if the top-level manifest omits it.
if ($FeaturesOnly -or $IncludeGpu) {
    $tree = @(cargo tree --locked --offline --edges normal --prefix none --format '{p}|{f}')
    if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect the locked Burn features.' }
    foreach ($package in 'burn-wgpu', 'burn-cubecl', 'burn-cubecl-fusion') {
        $entries = @($tree | Where-Object { $_.StartsWith("$package v") })
        if (!$entries.Count) { throw "Missing $package. Review the GPU backend configuration." }
        foreach ($entry in $entries) {
            if ($entry -match '\bautotune\b') { throw "GPU autotuning enabled in $entry" }
        }
        Write-Output "$package has autotuning disabled."
    }
    if ($FeaturesOnly) { return }
    # Avoid replaying an old executable built with the previous feature set.
    cargo build --locked --offline --release --jobs 1
    if ($LASTEXITCODE -ne 0) { throw 'Cannot build the checked release binary.' }
}

$exe = '.\target\release\rgt-chatbot.exe'
$checkpoint = 'checkpoints/chat-v1'
$hash = (Get-FileHash -LiteralPath "$checkpoint/model.mpk" -Algorithm SHA256).Hash
if ($hash -ne 'B80C6676AD875BDF23D48B81B790D3C2145655387325AE8FC6369E07ACA5B161') {
    throw 'This regression check requires the original chat-v1 weights. See docs/RESEARCH.md.'
}

$pairs = @(Get-Content -LiteralPath data/chat.txt | Where-Object { $_ -match ' => ' })
$rows = @(for ($i = 9; $i -lt $pairs.Count; $i += 10) {
    $question, $answer = $pairs[$i] -split ' => ', 2
    [pscustomobject]@{ Prompt = $question; Reference = $answer }
})
if ($rows.Count -ne 30) { throw 'Expected 30 chat-v1 validation prompts.' }
$inputLines = @($rows.Prompt) + 'exit'
$failures = @()
$backends = @('CPU')
if ($IncludeGpu) { $backends += 'WGPU' }
foreach ($backend in $backends) {
    $options = @('--checkpoint', $checkpoint, '--temp', '0', '--max-tokens', '24')
    $options += if ($backend -eq 'CPU') { '--cpu' } else { '--gpu' }
    foreach ($run in 1..$Runs) {
        $lines = @($inputLines | & $exe chat @options)
        if ($LASTEXITCODE -ne 0) { throw "$backend run $run failed." }
        $answers = @($lines | ForEach-Object {
            if ($_ -match '^You > Bot > (.*)$') { $Matches[1].Trim() }
        })
        if ($answers.Count -ne $rows.Count) { throw "$backend run $run returned $($answers.Count) replies." }
        $column = "$backend$run"
        $correct = 0
        $agree = 0
        for ($i = 0; $i -lt $rows.Count; $i++) {
            $row = $rows[$i]
            $row | Add-Member -NotePropertyName $column -NotePropertyValue $answers[$i]
            if ($row.Reference -ceq $answers[$i]) { $correct++ }
            if ($row.CPU1 -ceq $answers[$i]) { $agree++ }
        }
        Write-Output "$column  reference $correct/30  CPU1 agreement $agree/30"
        if ($correct -lt 24 -or $agree -ne 30) { $failures += $column }
    }
}
$rows | Export-Csv -LiteralPath target/chat-v1-replay.csv -NoTypeInformation -Encoding utf8
if ($failures.Count) { throw "Parity check failed for $failures. See target/chat-v1-replay.csv." }
