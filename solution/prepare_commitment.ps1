# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
# Fill only user-confirmed fields in a copy; signatures and signing date stay blank.
param([string]$TemplatePath = (Join-Path $PSScriptRoot '..\references\official\2026-官方承诺书.docx'))
$ErrorActionPreference = 'Stop'
$config = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'config.json') | ConvertFrom-Json
$output = Join-Path $PSScriptRoot "paper\A$($config.team_id)承诺书_待本人签名.docx"
Copy-Item -LiteralPath (Resolve-Path -LiteralPath $TemplatePath).Path -Destination $output
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $null
try {
  $doc = $word.Documents.Open($output, $false, $false)
  $paragraphCount = $doc.Paragraphs.Count
  $updatedFields = 0
  # Editing a COM collection during foreach can invalidate its enumerator.
  # Use a fixed, reverse index so each original paragraph is visited once.
  for ($paragraphIndex = $paragraphCount; $paragraphIndex -ge 1; $paragraphIndex--) {
    $paragraph = $doc.Paragraphs.Item($paragraphIndex)
    $value = [string]$paragraph.Range.Text
    if ($value.StartsWith('我们参赛选择的赛道是')) {
      $paragraph.Range.Text = "我们参赛选择的赛道是（从A、B中选择一项填写）： A`r"
      $updatedFields++
    } elseif ($value.StartsWith('我们的报名参赛队号为')) {
      $paragraph.Range.Text = "我们的报名参赛队号为（MCB打头的字母加数字编号）： $($config.team_id)`r"
      $updatedFields++
    } elseif ($value.StartsWith('队长学校')) {
      $paragraph.Range.Text = "队长学校（请填写完整的全名，不含院系名）： $($config.school)`r"
      $updatedFields++
    }
  }
  if ($updatedFields -ne 3) { throw "Expected exactly three confirmed fields, updated $updatedFields" }
  $doc.Save()
  $doc.ExportAsFixedFormat([IO.Path]::ChangeExtension($output,'.pdf'),17)
  Write-Output $output
} finally {
  if ($null -ne $doc) { $doc.Close($false) }
  $word.Quit()
}
