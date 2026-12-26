param(
    [string[]]$DocxPath = @(),
    [string]$MainDocxPath,
    [string]$FullDocxPath
)
$ErrorActionPreference = 'Stop'

$targets = @($DocxPath | Where-Object { $_ })
if ($MainDocxPath) { $targets += $MainDocxPath }
if ($FullDocxPath) { $targets += $FullDocxPath }
if ($targets.Count -eq 0) { $targets = @("$PSScriptRoot\paper\A_研究论文.docx") }
$targets = @($targets | Select-Object -Unique)

function Restore-ExplicitCircumflexMathAccents {
    param([Parameter(Mandatory = $true)][string]$Path)
    Add-Type -AssemblyName System.IO.Compression
    $tempPath = "$Path.accentpatch.tmp"
    $backupPath = "$Path.accentpatch.bak"
    if ((Test-Path -LiteralPath $tempPath) -or (Test-Path -LiteralPath $backupPath)) {
        throw "Accent-patch temporary path already exists for $Path"
    }
    $srcFile = $null; $dstFile = $null; $srcZip = $null; $dstZip = $null
    try {
        $srcFile = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
        $srcZip = [IO.Compression.ZipArchive]::new($srcFile, [IO.Compression.ZipArchiveMode]::Read, $true)
        $dstFile = [IO.File]::Open($tempPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
        $dstZip = [IO.Compression.ZipArchive]::new($dstFile, [IO.Compression.ZipArchiveMode]::Create, $true)
        $utf8NoBom = [Text.UTF8Encoding]::new($false)
        $restored = 0
        foreach ($entry in $srcZip.Entries) {
            $newEntry = $dstZip.CreateEntry($entry.FullName, [IO.Compression.CompressionLevel]::Optimal)
            $newEntry.LastWriteTime = $entry.LastWriteTime
            $sourceStream = $entry.Open()
            $targetStream = $newEntry.Open()
            try {
                if ($entry.FullName -eq 'word/document.xml') {
                    $reader = [IO.StreamReader]::new($sourceStream, [Text.Encoding]::UTF8, $true)
                    $xml = $reader.ReadToEnd()
                    $reader.Dispose()
                    $pattern = '(<m:accPr>)(?!<m:chr)'
                    $restored = [regex]::Matches($xml, $pattern).Count
                    if ($restored -gt 0) {
                        $replacement = '$1<m:chr m:val="' + [char]0x0302 + '"/>'
                        $xml = [regex]::Replace($xml, $pattern, $replacement)
                    }
                    $bytes = $utf8NoBom.GetBytes($xml)
                    $targetStream.Write($bytes, 0, $bytes.Length)
                } else {
                    $sourceStream.CopyTo($targetStream)
                }
            } finally {
                $sourceStream.Dispose()
                $targetStream.Dispose()
            }
        }
        $dstZip.Dispose(); $dstZip = $null
        $srcZip.Dispose(); $srcZip = $null
        $dstFile.Dispose(); $dstFile = $null
        $srcFile.Dispose(); $srcFile = $null
        if ($restored -gt 0) {
            [IO.File]::Replace($tempPath, $Path, $backupPath, $true)
            [IO.File]::Delete($backupPath)
            Write-Output "Restored $restored explicit U+0302 accent value(s) in $Path"
        } else {
            [IO.File]::Delete($tempPath)
        }
    } finally {
        if ($null -ne $dstZip) { $dstZip.Dispose() }
        if ($null -ne $srcZip) { $srcZip.Dispose() }
        if ($null -ne $dstFile) { $dstFile.Dispose() }
        if ($null -ne $srcFile) { $srcFile.Dispose() }
        if (Test-Path -LiteralPath $tempPath) { [IO.File]::Delete($tempPath) }
        if (Test-Path -LiteralPath $backupPath) { [IO.File]::Delete($backupPath) }
    }
}

$wordApp = $null
try {
    $wordApp = New-Object -ComObject Word.Application
    $wordApp.Visible = $false
    $wordApp.DisplayAlerts = 0
    foreach ($candidate in $targets) {
        $resolvedDocx = (Resolve-Path -LiteralPath $candidate).Path
        $pdfPath = [IO.Path]::ChangeExtension($resolvedDocx, '.pdf')
        $wordDoc = $null
        try {
            $wordDoc = $wordApp.Documents.Open($resolvedDocx, $false, $false)
            $wordDoc.Fields.Update() | Out-Null
            foreach ($toc in $wordDoc.TablesOfContents) { $toc.Update() }
            $wordDoc.Repaginate()
            foreach ($toc in $wordDoc.TablesOfContents) { $toc.UpdatePageNumbers() }
            $wordDoc.Fields.Update() | Out-Null
            $wordDoc.Save()
            $wordDoc.ExportAsFixedFormat($pdfPath, 17)
            Write-Output $pdfPath
        } finally {
            if ($null -ne $wordDoc) {
                $wordDoc.Close($false)
                [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($wordDoc)
            }
        }
        Restore-ExplicitCircumflexMathAccents -Path $resolvedDocx
        $metadataPython = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
        if (-not (Test-Path -LiteralPath $metadataPython)) { $metadataPython = 'python' }
        & $metadataPython -X utf8 (Join-Path $PSScriptRoot 'sanitize_docx_metadata.py') $resolvedDocx
        if ($LASTEXITCODE -ne 0) { throw 'DOCX anonymous metadata cleanup failed' }
    }
} finally {
    if ($null -ne $wordApp) {
        $wordApp.Quit()
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($wordApp)
    }
}
