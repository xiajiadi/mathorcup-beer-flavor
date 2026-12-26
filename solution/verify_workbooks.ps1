# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
param([string]$ResultsDirectory = (Join-Path $PSScriptRoot 'results'))
$ErrorActionPreference = 'Stop'
$resultRoot = (Resolve-Path -LiteralPath $ResultsDirectory).Path
$previewRoot = Join-Path $PSScriptRoot 'verification\xlsx_previews'
New-Item -ItemType Directory -Force -Path $previewRoot | Out-Null
$excel = New-Object -ComObject Excel.Application
$excel.Visible = $false
$excel.DisplayAlerts = $false
$records = @()
try {
  foreach ($file in Get-ChildItem -LiteralPath $resultRoot -Filter '*.xlsx') {
    $book = $null
    try {
      $book = $excel.Workbooks.Open($file.FullName, 0, $false)
      $excel.CalculateFullRebuild()
      $errors = @()
      foreach ($sheet in $book.Worksheets) {
        $address = $sheet.UsedRange.Address()
        $errorCount = $sheet.Evaluate("SUMPRODUCT(--ISERROR($address))")
        if ([double]$errorCount -gt 0) { $errors += "$($sheet.Name):$errorCount errors" }
      }
      if ($errors.Count -gt 0) { throw "Formula error cells: $($errors -join ', ')" }
      $book.Save()
      $sheet = $book.Worksheets.Item(1)
      if ($file.Name -like '*品评卡*') { $sheet = $book.Worksheets.Item('beer_1') }
      $sheet.PageSetup.PrintArea = $(if ($file.Name -like '*品评卡*') {'A1:AG94'} else {'A1:H18'})
      $sheet.PageSetup.Orientation = $(if ($file.Name -like '*品评卡*') {1} else {2})
      $sheet.PageSetup.Zoom = $false
      $sheet.PageSetup.FitToPagesWide = 1
      $sheet.PageSetup.FitToPagesTall = 1
      $sheet.PageSetup.LeftMargin = 18
      $sheet.PageSetup.RightMargin = 18
      $sheet.PageSetup.TopMargin = 18
      $sheet.PageSetup.BottomMargin = 18
      $preview = Join-Path $previewRoot ($file.BaseName + '.pdf')
      $sheet.ExportAsFixedFormat(0, $preview)
      if ($file.Name -notlike '*品评卡*') {
        $dataName = if ($file.Name -like '*Q2_*') {'完整Top3'} elseif ($file.Name -like '*Q3_*') {'生成完整化学谱'} else {'折外与全量长表'}
        $dataSheet = $book.Worksheets.Item($dataName)
        $dataSheet.PageSetup.PrintArea = 'A1:H18'
        $dataSheet.PageSetup.Orientation = 2
        $dataSheet.PageSetup.Zoom = $false
        $dataSheet.PageSetup.FitToPagesWide = 1
        $dataSheet.PageSetup.FitToPagesTall = 1
        $dataSheet.ExportAsFixedFormat(0, (Join-Path $previewRoot ($file.BaseName + '_数据区.pdf')))
      }
      $records += [pscustomobject]@{file=$file.Name; sheets=$book.Worksheets.Count; formula_errors=0; native_excel_recalculation='passed'; preview=[IO.Path]::GetFileName($preview)}
    } finally {
      if ($null -ne $book) { $book.Close($false) }
    }
  }
} finally {
  $excel.Quit()
  [System.Runtime.InteropServices.Marshal]::ReleaseComObject($excel) | Out-Null
}
$records | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'verification\xlsx_native_check.json') -Encoding utf8
$records | Format-Table -AutoSize
