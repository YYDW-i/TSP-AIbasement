param(
    [Parameter(Mandatory = $true)][string]$InputDocx,
    [Parameter(Mandatory = $true)][string]$OutputPdf
)
$ErrorActionPreference = 'Stop'
$inputPath = (Resolve-Path -LiteralPath $InputDocx).Path
$outputPath = [System.IO.Path]::GetFullPath($OutputPdf)
$outputFolder = [System.IO.Path]::GetDirectoryName($outputPath)
[void][System.IO.Directory]::CreateDirectory($outputFolder)
$word = $null
$document = $null
try {
    # New-Object requests our own Application object. Never attach to or stop
    # an existing user's Word process, and never use Stop-Process.
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    $document = $word.Documents.Open($inputPath, $false, $false, $false)
    [void]$document.Fields.Update()
    foreach ($section in $document.Sections) {
        foreach ($footer in $section.Footers) {
            [void]$footer.Range.Fields.Update()
        }
    }
    [void]$document.Repaginate()
    [void]$document.Save()
    # 17 = wdExportFormatPDF. Export the actual saved DOCX, preserving its
    # pagination, equations, figures, and fonts in the delivered PDF.
    [void]$document.ExportAsFixedFormat($outputPath, 17)
    if (-not (Test-Path -LiteralPath $outputPath -PathType Leaf)) {
        throw 'Microsoft Word did not create the requested PDF.'
    }
    [pscustomobject]@{ pdf = $outputPath; bytes = (Get-Item -LiteralPath $outputPath).Length } | ConvertTo-Json -Compress
}
finally {
    if ($null -ne $document) {
        try { [void]$document.Close(0) } finally {
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($document)
        }
    }
    if ($null -ne $word) {
        try { [void]$word.Quit(0) } finally {
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($word)
        }
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
