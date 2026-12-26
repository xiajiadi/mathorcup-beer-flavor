param([string]$Folder=$PSScriptRoot,[string]$Stem='MathorCup_A_复赛论文终稿30页版')
$ErrorActionPreference = 'Stop'
$docPath = Join-Path $Folder ($Stem + '.docx')
$pdfPath = Join-Path $Folder ($Stem + '.pdf')
$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $document = $word.Documents.Open($docPath, $false, $false)
    $document.Repaginate()
    foreach ($toc in $document.TablesOfContents) { $toc.Update() }
    [void]$document.Fields.Update()
    $document.Repaginate()
    foreach ($toc in $document.TablesOfContents) { $toc.UpdatePageNumbers() }
    $document.RemovePersonalInformation = $true
    $document.Save()
    $document.ExportAsFixedFormat($pdfPath, 17, $false, 0, 0, 1, 1, 0, $false, $true, 1)
    [pscustomobject]@{Pages=$document.ComputeStatistics(2); TOC=$document.TablesOfContents.Count; PDF=$pdfPath} | ConvertTo-Json
} finally {
    if ($null -ne $document) {
        $document.Close($false)
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($document)
    }
    if ($null -ne $word) {
        $word.Quit()
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($word)
    }
}


