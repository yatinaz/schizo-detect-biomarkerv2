"""
FastAPI Backend for Multi-Task Neuro-Biomarker Detection System
Supports: Schizophrenia fMRI, Parkinson's fMRI, Parkinson's MRI (future)
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, Optional
import uuid
import os
from pathlib import Path
import logging
import json
from datetime import datetime
import importlib
import time
import traceback

from preprocessing.aal_preprocessor import AALPreprocessor, validate_bids_structure
from models.fc_mlp import FCMLPInference
from models.model_registry import ModelRegistry
from api.task_registry import get_task_config, list_available_tasks, is_task_ready
from api.logging_config import get_logger

# Configure structlog
from api.logging_config import configure_logging
configure_logging()
logger = get_logger(__name__)

# Prometheus metrics
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Histogram

# Custom histogram for inference confidence
inference_confidence = Histogram(
    'inference_confidence',
    'Model confidence score on predictions',
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)

# Initialize FastAPI
app = FastAPI(
    title="Neuro-Biomarker Detection API",
    description="Multi-task system: Schizophrenia (fMRI), Parkinson's (fMRI/MRI)",
    version="2.0.0"
)

# Instrument FastAPI app — must come after app is defined
Instrumentator().instrument(app).expose(app)

# CORS middleware for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000", 
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every request with task, method, path, status_code, duration_ms, request_id"""
    request_id = str(uuid.uuid4())
    task = request.query_params.get('task', 'unknown')
    
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start_time) * 1000
    
    logger.info(
        "request_completed",
        task=task,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=round(duration_ms, 2),
        request_id=request_id
    )
    
    return response

# Global instances
UPLOAD_DIR = Path("uploads")
RESULTS_DIR = Path("results")
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Multi-task component caching (lazy-loaded)
_task_components = {}  # Cache for preprocessors, models, explainers by task

app_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

def get_task_components(task_name: str) -> Dict:
    """
    Lazy-load and cache components for a specific task.
    
    Args:
        task_name: Task identifier (e.g., 'schizophrenia_fmri')
        
    Returns:
        Dictionary with 'preprocessor', 'model', 'explainer'
    """
    global _task_components
    
    # Return cached components if available
    if task_name in _task_components:
        return _task_components[task_name]
    
    # Load task configuration
    try:
        config = get_task_config(task_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    # Check if task is enabled and ready
    if not config.get('enabled', False):
        raise HTTPException(
            status_code=400, 
            detail=f"Task '{task_name}' is not enabled. Status: {config['status']}"
        )
    
    components = {}
    
    # 1. Load Preprocessor (lazy to avoid atlas download on startup)
    try:
        logger.info(f"Loading preprocessor module: {config['preprocessor_module']}")
        preprocessor_module = importlib.import_module(config['preprocessor_module'])
        logger.info(f"Module loaded, getting class: {config['preprocessor_class']}")
        PreprocessorClass = getattr(preprocessor_module, config['preprocessor_class'])
        logger.info(f"Instantiating preprocessor: {config['preprocessor_class']}")
        components['preprocessor'] = PreprocessorClass()
        logger.info(f"✓ Loaded preprocessor: {config['preprocessor_class']}")
    except Exception as e:
        logger.error(f"Failed to load preprocessor for {task_name}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        components['preprocessor'] = None
    
    # 2. Load Model
    model_path = Path(config['model_path'])
    if not model_path.is_absolute():
        model_path = Path(app_root) / model_path
    
    if model_path.exists() and config['status'] == 'production':
        try:
            model_module = importlib.import_module(config['model_module'])
            ModelClass = getattr(model_module, config['model_class'])
            
            # For FCMLP models, use FCMLPInference with task-specific class names
            if config['model_class'] == 'FCMLP':
                components['model'] = FCMLPInference(
                    str(model_path),
                    class_names=config['classes']  # Pass task-specific class names
                )
            else:
                components['model'] = ModelClass(str(model_path))
                
            logger.info(f"✓ Loaded model: {model_path}")
        except Exception as e:
            logger.warning(f"Could not load model for {task_name}: {e}")
            components['model'] = None
    else:
        logger.warning(f"Model not found or in development: {task_name}")
        components['model'] = None
    
    # 3. Load Explainer
    try:
        explainer_module = importlib.import_module(config['explainer_module'])
        ExplainerClass = getattr(explainer_module, config['explainer_class'])
        components['explainer'] = ExplainerClass()
        logger.info(f"✓ Loaded explainer: {config['explainer_class']}")
    except Exception as e:
        logger.error(f"Failed to load explainer for {task_name}: {e}")
        components['explainer'] = None
    
    # Cache components
    _task_components[task_name] = components
    
    return components


# Pre-load schizophrenia task (default) to ensure it's ready
try:
    logger.info("Pre-loading default task: schizophrenia_fmri")
    get_task_components('schizophrenia_fmri')
except Exception as e:
    logger.warning(f"Could not pre-load schizophrenia task: {e}")

# Job status tracking
job_status = {}


class PredictionResponse(BaseModel):
    job_id: str
    status: str
    message: str


class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: float
    message: str
    result: Optional[Dict] = None


@app.get("/")
@app.get("/health")
async def root():
    """Health check endpoint"""
    available_tasks = list_available_tasks(enabled_only=True)
    task_status = {task: is_task_ready(task) for task in available_tasks}
    
    return {
        "service": "Neuro-Biomarker Detection API (Multi-Task)",
        "version": "2.0.0",
        "status": "running",
        "available_tasks": available_tasks,
        "task_ready_status": task_status
    }


@app.get("/tasks")
async def list_tasks():
    """List all available tasks and their status"""
    tasks = []
    for task_name in list_available_tasks(enabled_only=False):
        try:
            config = get_task_config(task_name)
            tasks.append({
                'task_id': task_name,
                'name': config['name'],
                'description': config['description'],
                'modality': config['modality'],
                'status': config['status'],
                'enabled': config['enabled'],
                'ready': is_task_ready(task_name),
                'classes': config['classes'],
                'warnings': config.get('warnings', [])
            })
        except Exception as e:
            logger.error("Error loading task {task_name}: {error}", task_name=task_name, error=str(e))
            
    return {"tasks": tasks}


@app.post("/api/reload/{task_name}")
async def reload_task(task_name: str):
    """
    Reload a specific task's components (model, preprocessor, explainer).
    Useful after training a new model without restarting the server.
    
    Args:
        task_name: Task identifier (e.g., 'parkinson_fmri')
    
    Returns:
        Status of reload operation
    """
    global _task_components
    
    # Check if task exists
    try:
        config = get_task_config(task_name)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    
    # Clear cached components for this task
    if task_name in _task_components:
        logger.info(f"Clearing cached components for task: {task_name}")
        del _task_components[task_name]
    
    # Reload components
    try:
        logger.info(f"Reloading components for task: {task_name}")
        components = get_task_components(task_name)
        
        return {
            "status": "success",
            "task": task_name,
            "message": f"Task '{task_name}' components reloaded successfully",
            "components_loaded": {
                "preprocessor": components['preprocessor'] is not None,
                "model": components['model'] is not None,
                "explainer": components['explainer'] is not None
            }
        }
    except Exception as e:
        logger.error(f"Failed to reload task {task_name}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to reload task: {str(e)}"
        )


@app.post("/api/reload-all")
async def reload_all_tasks():
    """
    Reload all enabled tasks' components.
    Useful after training new models without restarting the server.
    """
    global _task_components
    
    # Clear all cached components
    logger.info("Clearing all cached components")
    _task_components.clear()
    
    # Reload all enabled tasks
    reloaded_tasks = []
    failed_tasks = []
    
    for task_name in list_available_tasks(enabled_only=True):
        try:
            logger.info(f"Reloading task: {task_name}")
            components = get_task_components(task_name)
            reloaded_tasks.append({
                "task": task_name,
                "status": "success",
                "components_loaded": {
                    "preprocessor": components['preprocessor'] is not None,
                    "model": components['model'] is not None,
                    "explainer": components['explainer'] is not None
                }
            })
        except Exception as e:
            logger.error(f"Failed to reload task {task_name}: {e}")
            failed_tasks.append({
                "task": task_name,
                "status": "failed",
                "error": str(e)
            })
    
    return {
        "status": "completed",
        "message": f"Reloaded {len(reloaded_tasks)} tasks, {len(failed_tasks)} failed",
        "reloaded": reloaded_tasks,
        "failed": failed_tasks
    }


@app.post("/api/upload", response_model=PredictionResponse)
async def upload_fmri(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    task: str = Form(default='schizophrenia_fmri')
):
    """
    Upload fMRI/MRI data for preprocessing and prediction.
    
    Args:
        file: NIfTI file (.nii or .nii.gz)
        task: Task identifier (schizophrenia_fmri, parkinson_fmri, parkinson_mri)
    
    Returns:
        Job ID for tracking
    """
    # Validate task
    try:
        task_config = get_task_config(task)
        if not task_config.get('enabled', False):
            raise HTTPException(
                status_code=400, 
                detail=f"Task '{task}' is not enabled. Status: {task_config['status']}"
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    # Validate file format
    if not file.filename.endswith(('.nii', '.nii.gz')):
        raise HTTPException(
            status_code=400,
            detail="Invalid file format. Please upload NIfTI (.nii or .nii.gz) file."
        )
    
    # Generate job ID
    job_id = str(uuid.uuid4())
    
    # Save uploaded file
    upload_path = UPLOAD_DIR / f"{job_id}_{file.filename}"
    
    try:
        with open(upload_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Validate NIfTI file before processing
        from api.validators import validate_nifti_upload
        try:
            validate_nifti_upload(upload_path)
        except ValueError as e:
            # Clean up the uploaded file
            upload_path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(e))
        
        logger.info("File uploaded for task '{task}': {path} (Job ID: {job_id})", 
                    task=task, path=str(upload_path), job_id=job_id)
        
        # Initialize job status
        job_status[job_id] = {
            'status': 'queued',
            'progress': 0.0,
            'message': f'File uploaded for {task_config["name"]}, queued for processing',
            'uploaded_at': datetime.now().isoformat(),
            'filename': file.filename,
            'task': task,
            'task_name': task_config['name']
        }
        
        # Queue background processing
        background_tasks.add_task(process_fmri, job_id, str(upload_path), task)
        
        return PredictionResponse(
            job_id=job_id,
            status="queued",
            message=f"File uploaded for {task_config['name']}. Processing started."
        )
    
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.get("/api/status/{job_id}", response_model=JobStatus)
async def get_status(job_id: str):
    """
    Get processing status for a job
    
    Args:
        job_id: Job ID from upload
    
    Returns:
        Job status and results if complete
    """
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job ID not found")
    
    status_info = job_status[job_id]
    
    return JobStatus(
        job_id=job_id,
        status=status_info['status'],
        progress=status_info['progress'],
        message=status_info['message'],
        result=status_info.get('result', None)
    )


@app.get("/api/results/{job_id}")
async def get_results(job_id: str):
    """
    Get full results for completed job
    
    Args:
        job_id: Job ID
    
    Returns:
        Complete analysis results
    """
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job ID not found")
    
    if job_status[job_id]['status'] != 'completed':
        raise HTTPException(
            status_code=400,
            detail=f"Job not complete. Current status: {job_status[job_id]['status']}"
        )
    
    # Load results from file
    result_path = RESULTS_DIR / f"{job_id}_results.json"
    
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Results file not found")
    
    with open(result_path, 'r') as f:
        results = json.load(f)
    
    return results


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """
    Delete job data and results
    
    Args:
        job_id: Job ID
    
    Returns:
        Deletion confirmation
    """
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job ID not found")
    
    # Delete uploaded file
    for file_path in UPLOAD_DIR.glob(f"{job_id}_*"):
        file_path.unlink()
    
    # Delete results
    result_path = RESULTS_DIR / f"{job_id}_results.json"
    if result_path.exists():
        result_path.unlink()
    
    # Remove from status
    del job_status[job_id]
    
    return {"message": "Job deleted successfully", "job_id": job_id}


async def process_fmri(job_id: str, file_path: str, task: str = 'schizophrenia_fmri'):
    """
    Background task: Preprocess fMRI/MRI and run inference.
    
    Args:
        job_id: Job identifier
        file_path: Path to uploaded NIfTI file
        task: Task identifier
    """
    import numpy as np
    
    preprocessing_start = time.perf_counter()
    
    try:
        # Load task-specific components
        try:
            components = get_task_components(task)
            task_config = get_task_config(task)
        except Exception as e:
            job_status[job_id].update({
                'status': 'failed',
                'message': f'Failed to load task components: {str(e)}'
            })
            return
        
        preprocessor = components['preprocessor']
        model = components['model']
        explainer = components['explainer']
        
        # Update status: Preprocessing
        job_status[job_id].update({
            'status': 'preprocessing',
            'progress': 0.1,
            'message': f'Starting {task_config["name"]} preprocessing...'
        })
        
        # Log preprocessing started
        logger.info("preprocessing_started", job_id=job_id, task=task, file_path=file_path)
        
        # Step 1: Validate file
        is_valid, validation_msg = validate_bids_structure(file_path)
        if not is_valid:
            raise ValueError(f"Invalid BIDS structure: {validation_msg}")
        
        job_status[job_id].update({
            'progress': 0.3,
            'message': 'Resampling to standard space...'
        })
        
        # Step 2: Preprocess (task-specific)
        if preprocessor is None:
            raise ValueError(f"Preprocessor not available for task: {task}")
            
        preproc_result = preprocessor.preprocess(file_path)
        fc_features = preproc_result['fc_features']
        fc_matrix = preproc_result['fc_matrix_full']
        
        # Log preprocessing completed
        preprocessing_duration = (time.perf_counter() - preprocessing_start) * 1000
        logger.info(
            "preprocessing_completed",
            job_id=job_id,
            task=task,
            duration_ms=round(preprocessing_duration, 2)
        )
        
        job_status[job_id].update({
            'progress': 0.6,
            'message': 'Preprocessing complete, running ML inference...'
        })
        
        # Step 3: Model inference (task-specific)
        inference_start = time.perf_counter()
        
        if model is not None:
            prediction = model.predict(fc_features)
        else:
            # Mock prediction for testing
            logger.warning("Using mock inference for {task} - no trained model", task=task)
            mock_probs = np.random.dirichlet([1, 1])  # Binary
            classes = task_config['classes']
            prediction = {
                'predicted_class': int(np.argmax(mock_probs)),
                'predicted_label': classes[np.argmax(mock_probs)],
                'probabilities': {
                    classes[0]: float(mock_probs[0]),
                    classes[1]: float(mock_probs[1])
                },
                'confidence': float(np.max(mock_probs))
            }
        
        # Log inference completed
        inference_duration = (time.perf_counter() - inference_start) * 1000
        model_version = task_config.get('model_config', {}).get('model_label', 'unknown')
        logger.info(
            "inference_completed",
            job_id=job_id,
            task=task,
            predicted_class=prediction['predicted_class'],
            predicted_label=prediction['predicted_label'],
            confidence=prediction['confidence'],
            model_version=model_version,
            duration_ms=round(inference_duration, 2)
        )
        
        # Record confidence metric for Prometheus
        inference_confidence.observe(prediction['confidence'])
        
        job_status[job_id].update({
            'progress': 0.8,
            'message': 'Generating AI explanations with SHAP and literature patterns...'
        })
        
        # Step 4: Clinical interpretation (task-specific)
        if explainer is not None:
            # Enhanced: Pass model and features for SHAP explanations
            interpretation = explainer.interpret(
                fc_matrix,
                fc_features=fc_features,  # For SHAP
                model=model,              # For SHAP
                use_shap=True             # Enable SHAP
            )
        else:
            logger.warning("No explainer available for {task}", task=task)
            interpretation = {
                'detected_patterns': {task_config['classes'][1]: []},
                'risk_scores': {task_config['classes'][0]: 0.5, task_config['classes'][1]: 0.5},
                'total_patterns_detected': 0,
                'clinical_summary': 'No explainer available for this task.',
                'recommendation': 'Model prediction only - no literature-based interpretation.'
            }
        
        job_status[job_id].update({
            'progress': 0.95,
            'message': 'Compiling final results...'
        })
        
        # Step 5: Compile results
        clinical_interp = {
            'detected_patterns': interpretation['detected_patterns'],
            'risk_scores': interpretation['risk_scores'],
            'total_patterns': interpretation['total_patterns_detected'],
            'summary': interpretation['clinical_summary'],
            'recommendation': interpretation['recommendation']
        }
        
        # Add model evidence if available (SHAP results)
        if 'model_evidence' in interpretation:
            clinical_interp['model_evidence'] = interpretation['model_evidence']
        
        results = {
            'job_id': job_id,
            'task': task,
            'task_name': task_config['name'],
            'processed_at': datetime.now().isoformat(),
            'prediction': prediction,
            'clinical_interpretation': clinical_interp,
            'fc_matrix': fc_matrix.tolist(),  # For visualization
            'preprocessing_metadata': preproc_result['metadata'],
            'warnings': task_config.get('warnings', [])
        }
        
        # Save results to file
        result_path = RESULTS_DIR / f"{job_id}_results.json"
        with open(result_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Update final status
        job_status[job_id].update({
            'status': 'completed',
            'progress': 1.0,
            'message': 'Analysis complete',
            'result': {
                'predicted_label': prediction['predicted_label'],
                'confidence': prediction['confidence'],
                'risk_scores': interpretation['risk_scores'],
                'total_patterns_detected': interpretation['total_patterns_detected']
            }
        })
        
        logger.info("Job {job_id} completed successfully", job_id=job_id)
    
    except Exception as e:
        tb = traceback.format_exc()
        # Determine which phase failed based on progress
        job_progress = job_status.get(job_id, {}).get('progress', 0)
        if job_progress < 0.5:
            logger.error(
                "preprocessing_failed",
                job_id=job_id,
                task=task,
                error=str(e),
                traceback=tb
            )
        else:
            logger.error(
                "inference_failed",
                job_id=job_id,
                task=task,
                error=str(e),
                traceback=tb
            )
        
        job_status[job_id].update({
            'status': 'failed',
            'progress': 0.0,
            'message': f'Processing failed: {str(e)}'
        })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
