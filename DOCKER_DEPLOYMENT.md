# Docker Deployment Guide

## TL;DR - Quick Start for Teammates

```bash
# 1. Start the application
docker compose up -d

# 2. Open browser to http://localhost:3000

# 3. Upload any .nii or .nii.gz file (test files in data/raw/ds004302/)

# 4. Click "Upload & Analyze" and wait ~10 seconds

# 5. View results!

# Stop when done
docker compose down
```

---

## Full Documentation

### Prerequisites
- Docker 20.10+
- Docker Compose 2.0+
- 8GB RAM minimum
- 20GB disk space

### Build and Run

```bash
# Clone repository (if not already done)
git clone <repository-url>
cd schizo-detect-biomarker

# Build and start all services
docker compose up -d

# Check status
docker compose ps

# View logs
docker compose logs -f backend
docker compose logs -f frontend
```

Access the application:
- **Frontend UI**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs

### Test the Application

1. Open http://localhost:3000 in your browser
2. Upload a test fMRI file from `data/raw/ds004302/` directory:
   - Example: `sub-19/func/sub-19_task-speech_bold.nii.gz`
3. Click "Upload & Analyze"
4. Watch the progress bar animate (takes ~10 seconds)
5. View the risk assessment results

**Accepted File Formats**: `.nii` or `.nii.gz` (NIfTI format only)

### Stop Services

```bash
docker compose down

# Remove volumes (clears uploaded files and cache)
docker compose down -v
```

## Architecture

```
┌─────────────────┐
│   Frontend      │
│   (React/Vite)  │
│   Port: 3000    │
└────────┬────────┘
         │
         │ HTTP/API
         │
┌────────▼────────┐
│   Backend       │
│   (FastAPI)     │
│   Port: 8000    │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
┌───▼──┐  ┌──▼───┐
│Models│  │Data  │
│Volume│  │Volume│
└──────┘  └──────┘
```

## Volume Mounts

1. **`./data:/app/data`**: Stores uploaded fMRI files (persistent)
2. **`./models:/app/models`**: Trained model checkpoints (persistent)
3. **`nilearn_cache`**: AAL atlas cache (named volume, persistent across restarts)

**Important**: The `data/raw/ds004302/` directory contains sample fMRI files for testing.

## Supported File Formats

The system accepts **4D fMRI data** in NIfTI format:
- **`.nii.gz`** (compressed NIfTI) - Recommended
- **`.nii`** (uncompressed NIfTI)

**File Requirements**:
- Must be 4D BOLD fMRI data (x, y, z, timepoints)
- Any valid NIfTI file will be processed
- No strict BIDS naming required (flexible filenames accepted)
- Recommended size: 10-500 MB (typical fMRI scan)

**Not Supported**:
- GIfTI format (`.gii`)
- ANALYZE format (`.hdr/.img`)
- DICOM format (`.dcm`)

**Where to Get Test Data**:
- Use included sample data: `data/raw/ds004302/sub-*/func/*.nii.gz`
- Download from OpenNeuro: https://openneuro.org
- Use your own fMRI scans in NIfTI format

## Environment Variables

### Backend (Dockerfile.backend)
- `PYTHONUNBUFFERED=1`: Real-time Python logging
- `AAL_ATLAS_CACHED=true`: Skip atlas download if cached

### Frontend (nginx.conf)
- Backend proxy: `http://backend:8000`
- Timeout: 300s (for fMRI preprocessing)

## Production Considerations

### Security
1. Add authentication middleware
2. Use HTTPS (add SSL certificates)
3. Limit upload file size
4. Add rate limiting

### Performance
1. Use GPU-enabled Docker base image:
   ```dockerfile
   FROM pytorch/pytorch:2.0.1-cuda11.8-cudnn8-runtime
   ```

2. Add Redis for job queue:
   ```yaml
   redis:
     image: redis:7-alpine
     ports:
       - "6379:6379"
   ```

### Scaling
1. Horizontal scaling with nginx load balancer
2. Separate preprocessing workers
3. Model serving with multiple replicas

## Troubleshooting

### Backend won't start
```bash
# Check logs
docker compose logs backend

# Common issues:
# 1. Port 8000 already in use
docker compose down && docker compose up -d

# 2. Missing models - Check if model file exists
ls -lh models/  # Should contain fc_mlp_*.pth file

# 3. Rebuild if code changed
docker compose up -d --build backend
```

### Frontend can't connect to backend
```bash
# Check if both containers are running
docker compose ps

# Verify backend is healthy
curl http://localhost:8000/health

# Should return: {"status":"healthy"}

# Check network connectivity
docker network inspect schizo-detect-biomarker_default
```

### Upload fails with "413 Request Entity Too Large"
```bash
# This should not happen (nginx configured for 1GB max)
# Check nginx.conf has: client_max_body_size 1024M

# Verify nginx configuration
docker compose exec frontend cat /etc/nginx/conf.d/default.conf | grep client_max_body_size
```

### Progress bar stuck at 0%
```bash
# Check browser console for errors (F12 → Console tab)
# Verify backend is processing:
docker compose logs -f backend

# Try clearing browser cache and reload
```

### Analysis fails or returns errors
```bash
# Check backend logs for detailed error
docker compose logs backend | tail -50

# Common issues:
# 1. Invalid NIfTI file - must be 4D BOLD data
# 2. File corrupted - try different test file
# 3. Out of memory - increase Docker memory limit

# Test with known-good file
# Use: data/raw/ds004302/sub-19/func/sub-19_task-speech_bold.nii.gz
```

### Out of memory
```bash
# Increase Docker memory limit
# Docker Desktop → Settings → Resources → Memory: 8GB+

# Monitor resource usage
docker stats
```

### AAL atlas download fails
```bash
# Pre-download atlas before building
python3 << EOF
from nilearn import datasets
datasets.fetch_atlas_aal(version='SPM12')
EOF

# Copy to volume
docker cp ~/nilearn_data fmri-biomarker-backend:/root/nilearn_data
```

## Development Mode

For faster iteration during development:

```yaml
# docker-compose.dev.yml
services:
  backend:
    volumes:
      - ./src:/app/src  # Live code reload
    environment:
      - DEBUG=true
```

Run with:
```bash
docker-compose -f docker-compose.yml -f docker-compose.dev.yml up
```

## CI/CD Integration

### GitHub Actions Example

```yaml
name: Build and Push Docker Images

on:
  push:
    branches: [main]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Build backend
        run: docker build -f Dockerfile.backend -t fmri-backend:latest .
      
      - name: Build frontend
        run: docker build -f Dockerfile.frontend -t fmri-frontend:latest .
      
      - name: Push to registry
        run: |
          docker tag fmri-backend:latest your-registry/fmri-backend:latest
          docker push your-registry/fmri-backend:latest
```

## Health Checks

Both services include health checks:

- **Backend**: `GET /health` every 30s
- **Frontend**: nginx status check every 30s

Check health status:
```bash
docker-compose ps  # Shows health: healthy/unhealthy
```
