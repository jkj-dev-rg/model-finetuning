# Build SigLIP2 fine-tuning Docker image and push to AWS ECR
# Usage: .\build_and_push.ps1 [-Region us-east-1] [-Repository model-finetuning] [-ModelName siglip2]

param(
    [string]$Region = "us-east-1",
    [string]$Repository = "model-finetuning",
    [string]$ModelName = "siglip2"
)

$ErrorActionPreference = "Stop"

Write-Host "======================================="
Write-Host "SigLIP2 Fine-Tuning - Build & Push"
Write-Host "======================================="

# Get AWS account ID
$AccountId = aws sts get-caller-identity --query Account --output text 2>$null
if (-not $AccountId) {
    Write-Host "Error: Could not get AWS account ID. Configure AWS CLI first." -ForegroundColor Red
    exit 1
}

$FullName = "${AccountId}.dkr.ecr.${Region}.amazonaws.com/${Repository}:${ModelName}"
Write-Host "Account ID:   $AccountId"
Write-Host "Region:       $Region"
Write-Host "Repository:   $Repository"
Write-Host "Model/Tag:    $ModelName"
Write-Host "Image:        $FullName"
Write-Host "======================================="

# Create ECR repository if it doesn't exist
Write-Host ""
Write-Host "Step 1: Creating ECR repository (if needed)..."
$null = aws ecr describe-repositories --repository-names $Repository --region $Region 2>$null
if ($LASTEXITCODE -ne 0) {
    aws ecr create-repository --repository-name $Repository --region $Region
}
Write-Host "  Done"

# Login to ECR (use temp file + Start-Process to avoid pipe hang on Windows)
Write-Host ""
Write-Host "Step 2: Logging in to ECR..."
$Registry = "${AccountId}.dkr.ecr.${Region}.amazonaws.com"
try {
    $ecrPassword = aws ecr get-login-password --region $Region 2>&1
    if ($LASTEXITCODE -ne 0) { throw "aws ecr get-login-password failed" }
    $tempFile = [System.IO.Path]::GetTempFileName()
    Set-Content -Path $tempFile -Value $ecrPassword -NoNewline -ErrorAction Stop
    $proc = Start-Process -FilePath "docker" -ArgumentList "login", "--username", "AWS", "--password-stdin", $Registry -RedirectStandardInput $tempFile -Wait -PassThru -NoNewWindow
    Remove-Item $tempFile -Force -ErrorAction SilentlyContinue
    if ($proc.ExitCode -ne 0) {
        Write-Host "  ERROR: docker login failed (exit code $($proc.ExitCode))." -ForegroundColor Red
        exit 1
    }
    Write-Host "  Done"
}
catch {
    Write-Host "  ERROR: Failed to login to ECR. Check AWS credentials, Docker daemon, and network." -ForegroundColor Red
    Write-Host "  Details: $($_.Exception.Message)" -ForegroundColor Red
    if (Test-Path $tempFile) { Remove-Item $tempFile -Force -ErrorAction SilentlyContinue }
    exit 1
}

# Build
Write-Host ""
Write-Host "Step 3: Building Docker image..."
docker build -t "${Repository}:${ModelName}" .
Write-Host "  Done"

# Tag for ECR
Write-Host ""
Write-Host "Step 4: Tagging image..."
docker tag "${Repository}:${ModelName}" $FullName
Write-Host "  Done"

# Push
Write-Host ""
Write-Host "Step 5: Pushing to ECR..."
docker push $FullName
Write-Host "  Done"

Write-Host ""
Write-Host "======================================="
Write-Host "SUCCESS"
Write-Host "======================================="
Write-Host "Image URI: $FullName"
Write-Host ""
Write-Host "Use this URI for SageMaker training jobs."
Write-Host ""
