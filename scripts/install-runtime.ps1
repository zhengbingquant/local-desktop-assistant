param(
    [string]$Tag,
    [ValidateSet('cuda-13','cuda-12','vulkan','cpu')][string]$Backend,
    [switch]$Force, [switch]$DryRun
)
$options = @('install-runtime')
if ($Tag) { $options += @('--tag', $Tag) }
if ($Backend) { $options += @('--backend', $Backend) }
if ($Force) { $options += '--force' }
if ($DryRun) { $options += '--dry-run' }
& (Join-Path $PSScriptRoot 'invoke-luma.ps1') @options
exit $LASTEXITCODE
