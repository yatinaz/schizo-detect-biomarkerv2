import React, { useState, useEffect } from 'react'

function ProgressTracker({ status }) {
  const [logs, setLogs] = useState([])

  // Processing stages with terminal-style messages
  const stages = [
    { threshold: 0.0, message: '🚀 Initializing analysis pipeline...', icon: '⏳' },
    { threshold: 0.1, message: '📋 Validating fMRI file format...', icon: '✓' },
    { threshold: 0.2, message: '🧠 Loading AAL116 brain atlas...', icon: '✓' },
    { threshold: 0.3, message: '🔄 Resampling to standard space...', icon: '⏳' },
    { threshold: 0.4, message: '📊 Extracting 116 ROI time series...', icon: '⏳' },
    { threshold: 0.5, message: '🔗 Computing functional connectivity matrix (6670 connections)...', icon: '⏳' },
    { threshold: 0.6, message: '✅ Preprocessing complete', icon: '✓' },
    { threshold: 0.65, message: '🤖 Loading trained FC-MLP model...', icon: '✓' },
    { threshold: 0.7, message: '🔮 Running neural network inference...', icon: '⏳' },
    { threshold: 0.8, message: '📈 Generating clinical interpretation...', icon: '⏳' },
    { threshold: 0.85, message: '🔍 Detecting literature-based FC patterns...', icon: '⏳' },
    { threshold: 0.95, message: '💾 Compiling results...', icon: '✓' },
    { threshold: 1.0, message: '🎉 Analysis complete!', icon: '✓' }
  ]

  useEffect(() => {
    // Add new log entries as progress advances
    const currentProgress = status.progress || 0
    const newLogs = stages
      .filter(stage => currentProgress >= stage.threshold)
      .map((stage, idx) => ({
        id: idx,
        message: stage.message,
        icon: currentProgress > stage.threshold + 0.05 ? '✓' : stage.icon,
        timestamp: new Date().toLocaleTimeString()
      }))
    
    setLogs(newLogs)
  }, [status.progress])

  const getStatusClass = (statusStr) => {
    return `status-${statusStr.replace('_', '-')}`
  }

  const getStatusEmoji = () => {
    switch(status.status) {
      case 'queued': return '⏸️'
      case 'preprocessing': return '⚙️'
      case 'completed': return '✅'
      case 'failed': return '❌'
      default: return '📊'
    }
  }

  return (
    <div className="upload-section">
      <h2>Analysis Progress</h2>
      
      <div style={{ marginBottom: '20px' }}>
        <span className={`status-badge ${getStatusClass(status.status)}`}>
          {getStatusEmoji()} {status.status.toUpperCase()}
        </span>
      </div>

      {/* Progress Bar */}
      <div className="progress-bar" style={{ marginBottom: '20px' }}>
        <div 
          className="progress-fill" 
          style={{ 
            width: `${status.progress * 100}%`,
            transition: 'width 0.3s ease-in-out'
          }}
        />
      </div>

      <div style={{ 
        fontSize: '14px', 
        color: '#666', 
        marginBottom: '15px',
        fontWeight: 'bold'
      }}>
        Progress: {Math.round(status.progress * 100)}% • {status.message}
      </div>

      {/* Terminal-style Log Output */}
      <div style={{
        background: '#1e1e1e',
        color: '#d4d4d4',
        padding: '15px',
        borderRadius: '6px',
        fontFamily: 'monospace',
        fontSize: '13px',
        maxHeight: '300px',
        overflowY: 'auto',
        border: '1px solid #333'
      }}>
        <div style={{ 
          color: '#858585', 
          marginBottom: '10px',
          borderBottom: '1px solid #333',
          paddingBottom: '5px'
        }}>
          === fMRI Processing Pipeline ===
        </div>
        {logs.map((log, idx) => (
          <div 
            key={log.id}
            style={{ 
              marginBottom: '6px',
              paddingLeft: '5px',
              animation: 'fadeIn 0.3s ease-in',
              color: log.icon === '✓' ? '#4caf50' : log.icon === '⏳' ? '#ffa726' : '#d4d4d4'
            }}
          >
            <span style={{ color: '#858585', fontSize: '11px' }}>
              [{log.timestamp}]
            </span>
            {' '}
            <span style={{ color: log.icon === '✓' ? '#4caf50' : '#ffa726' }}>
              {log.icon}
            </span>
            {' '}
            {log.message}
          </div>
        ))}
        {status.status === 'preprocessing' && (
          <div style={{ 
            color: '#ffa726',
            animation: 'blink 1.5s infinite',
            marginTop: '10px'
          }}>
            ▶ Processing...
          </div>
        )}
      </div>

      <style>{`
        @keyframes fadeIn {
          from { opacity: 0; transform: translateY(-5px); }
          to { opacity: 1; transform: translateY(0); }
        }
        @keyframes blink {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.5; }
        }
      `}</style>
    </div>
  )
}

export default ProgressTracker
