#!/bin/bash
# Docker entrypoint that sets up git hooks automatically
# This ensures ALL team members get the pre-push checks, no manual setup needed

set -e

echo "🐳 Docker container starting..."

# Verify atlas files are present (workaround for Windows/WSL2 COPY issues)
echo "🔍 Verifying atlas files..."
if [ ! -f "/root/nilearn_data/aal_SPM12/aal/atlas/AAL.nii" ]; then
    echo "   ⚠️  Atlas files missing! This is a known Windows/WSL2 Docker issue."
    echo "   Attempting to copy from /app/atlas_data..."
    
    if [ -d "/app/atlas_data/aal_SPM12" ]; then
        cp -r /app/atlas_data/aal_SPM12/* /root/nilearn_data/aal_SPM12/ 2>/dev/null || true
        echo "   ✅ Atlas files copied from backup location"
    else
        echo "   ❌ ERROR: Atlas files not found anywhere!"
        echo "   The Docker image may be corrupted. Try: docker compose build --no-cache"
    fi
else
    echo "   ✅ Atlas files verified"
fi

# Fix volume permissions (for Windows/WSL2 compatibility)
echo "🔧 Fixing volume permissions..."
chmod -R 755 /app/data /app/models 2>/dev/null || true
echo "   ✅ Permissions updated"

# Install git hook automatically if .git exists
if [ -d ".git" ]; then
    echo "📋 Installing git pre-push hook..."
    
    # Create hooks directory if it doesn't exist
    mkdir -p .git/hooks
    
    # Copy our pre-push hook
    if [ -f "scripts/pre-push-hook.sh" ]; then
        cp scripts/pre-push-hook.sh .git/hooks/pre-push
        chmod +x .git/hooks/pre-push
        echo "   ✅ Git pre-push hook installed"
        echo "   This will run automatically before every 'git push'"
    else
        echo "   ⚠️  pre-push-hook.sh not found, skipping"
    fi
else
    echo "   ℹ️  Not a git repository, skipping hook installation"
fi

# Run the actual command (e.g., bash, python, uvicorn)
exec "$@"
