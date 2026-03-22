import React, { useState, useCallback } from 'react'
import axios from 'axios'
import { useDropzone } from 'react-dropzone'
import RiskReport from './components/RiskReport'
import TaskSelector from './components/TaskSelector'

// Use relative URL so nginx can proxy to backend
const API_BASE = ''

function App() {
  const [file, setFile] = useState(null)
  const [results, setResults] = useState(null)
  const [error, setError] = useState(null)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [progress, setProgress] = useState(0)
  const [selectedTask, setSelectedTask] = useState('schizophrenia_fmri')

  // File upload dropzone
  const onDrop = useCallback(acceptedFiles => {
    if (acceptedFiles.length > 0) {
      setFile(acceptedFiles[0])
      setError(null)
    }
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'application/gzip': ['.nii.gz'],
      'application/octet-stream': ['.nii']
    },
    maxFiles: 1
  })

  // Upload file
  const handleUpload = async () => {
    if (!file) return

    setError(null)
    setResults(null)
    setIsAnalyzing(true)
    setProgress(0)

    // Start smooth progress animation
    let currentProgress = 0
    const progressInterval = setInterval(() => {
      currentProgress += 1
      if (currentProgress <= 90) {
        setProgress(currentProgress)
      }
    }, 100) // Increment by 1% every 100ms, reaches 90% in 9 seconds

    const formData = new FormData()
    formData.append('file', file)
    formData.append('task', selectedTask)  // Include selected task

    try {
      // Upload file
      const uploadResponse = await axios.post(`${API_BASE}/api/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })

      const { job_id } = uploadResponse.data

      // Poll for completion
      const pollInterval = setInterval(async () => {
        try {
          const statusResponse = await axios.get(`${API_BASE}/api/status/${job_id}`)
          
          if (statusResponse.data.status === 'completed') {
            clearInterval(pollInterval)
            clearInterval(progressInterval)
            
            // Jump to 95%, then 100%
            setProgress(95)
            setTimeout(() => {
              setProgress(100)
              
              // Fetch and show results
              setTimeout(async () => {
                const resultsResponse = await axios.get(`${API_BASE}/api/results/${job_id}`)
                setResults(resultsResponse.data)
                setIsAnalyzing(false)
                setProgress(0)
              }, 500)
            }, 300)
          } else if (statusResponse.data.status === 'failed') {
            clearInterval(pollInterval)
            clearInterval(progressInterval)
            setError(statusResponse.data.message || 'Analysis failed')
            setIsAnalyzing(false)
            setProgress(0)
          }
        } catch (err) {
          console.error('Polling error:', err)
        }
      }, 500)

    } catch (err) {
      clearInterval(progressInterval)
      setError(err.response?.data?.detail || 'Upload failed')
      setIsAnalyzing(false)
      setProgress(0)
    }
  }

  return (
    <div className="container">
      <header className="header">
        <h1>🧠 Neuro-Biomarker Detection System</h1>
        <p>Multi-Task AI-Powered Disease Classification from fMRI/MRI</p>
      </header>

      {/* Task Selection */}
      <TaskSelector 
        selectedTask={selectedTask} 
        onTaskChange={(task) => {
          setSelectedTask(task)
          setFile(null)  // Clear file when task changes
          setResults(null)
          setError(null)
        }} 
      />

      {/* Upload Section */}
      <div className="upload-section">
        <h2>Upload Brain Imaging Data</h2>
        <p>Upload raw BOLD fMRI or structural MRI data in NIfTI format (.nii or .nii.gz)</p>
        
        <div 
          {...getRootProps()} 
          className={`dropzone ${isDragActive ? 'active' : ''}`}
        >
          <input {...getInputProps()} />
          {file ? (
            <div>
              <p>✓ Selected: {file.name}</p>
              <p>{(file.size / 1024 / 1024).toFixed(2)} MB</p>
            </div>
          ) : (
            <div>
              <p>📁 Drag & drop fMRI file here, or click to browse</p>
              <p style={{ fontSize: '14px', color: '#666' }}>
                Accepts .nii or .nii.gz files
              </p>
            </div>
          )}
        </div>

        <button 
          className="btn btn-primary" 
          onClick={handleUpload}
          disabled={!file || isAnalyzing}
          style={{ marginTop: '20px' }}
        >
          {isAnalyzing ? 'Analyzing...' : 'Upload & Analyze'}
        </button>

        {error && (
          <div style={{ 
            marginTop: '20px', 
            padding: '15px', 
            background: '#ffebee', 
            color: '#c62828',
            borderRadius: '4px'
          }}>
            ⚠️ {error}
          </div>
        )}
      </div>

      {/* Progress Bar */}
      {isAnalyzing && (
        <div style={{
          marginTop: '40px',
          padding: '30px',
          background: '#fff',
          borderRadius: '8px',
          boxShadow: '0 2px 10px rgba(0,0,0,0.1)'
        }}>
          <h3 style={{ marginBottom: '20px', color: '#1976d2' }}>
            🧠 Analyzing fMRI Data...
          </h3>
          
          <div style={{
            width: '100%',
            height: '30px',
            background: '#e0e0e0',
            borderRadius: '15px',
            overflow: 'hidden',
            position: 'relative'
          }}>
            <div style={{
              width: `${progress}%`,
              height: '100%',
              background: 'linear-gradient(90deg, #1976d2, #42a5f5)',
              borderRadius: '15px',
              transition: 'width 0.3s ease',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'flex-end',
              paddingRight: '10px',
              color: '#fff',
              fontWeight: 'bold',
              fontSize: '14px'
            }}>
              {progress > 10 && `${progress}%`}
            </div>
          </div>
          
          <p style={{ 
            marginTop: '15px', 
            color: '#666',
            fontSize: '14px',
            textAlign: 'center'
          }}>
            {progress < 30 && '📋 Preprocessing fMRI data...'}
            {progress >= 30 && progress < 60 && '🧠 Extracting brain connectivity features...'}
            {progress >= 60 && progress < 85 && '🤖 Running neural network analysis...'}
            {progress >= 85 && progress < 95 && '📊 Generating clinical interpretation...'}
            {progress >= 95 && '✅ Finalizing results...'}
          </p>
        </div>
      )}

      {/* Results Section */}
      {results && (
        <RiskReport results={results} />
      )}
    </div>
  )
}

export default App
