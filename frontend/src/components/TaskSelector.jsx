import React, { useState, useEffect } from 'react'

function TaskSelector({ onTaskChange, selectedTask }) {
  const [tasks, setTasks] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  // Fetch available tasks from backend
  useEffect(() => {
    fetch('/tasks')  // Use relative URL to go through nginx proxy
      .then(res => res.json())
      .then(data => {
        // Filter only enabled tasks
        const enabledTasks = data.tasks.filter(task => task.enabled)
        setTasks(enabledTasks)
        setLoading(false)
        
        // Set default task if none selected
        if (!selectedTask && enabledTasks.length > 0) {
          onTaskChange(enabledTasks[0].task_id)
        }
      })
      .catch(err => {
        console.error('Failed to fetch tasks:', err)
        setError('Failed to load tasks')
        setLoading(false)
      })
  }, [])

  if (loading) {
    return <div style={{ marginBottom: '20px' }}>Loading tasks...</div>
  }

  if (error) {
    return <div style={{ marginBottom: '20px', color: '#d32f2f' }}>{error}</div>
  }

  return (
    <div style={{ marginBottom: '30px' }}>
      <h3 style={{ marginBottom: '15px' }}>Select Analysis Task</h3>
      <div style={{ 
        display: 'flex', 
        gap: '15px', 
        flexWrap: 'wrap',
        marginBottom: '10px'
      }}>
        {tasks.map(task => (
          <div
            key={task.task_id}
            onClick={() => onTaskChange(task.task_id)}
            style={{
              flex: '1 1 300px',
              padding: '20px',
              border: selectedTask === task.task_id ? '3px solid #1976d2' : '2px solid #ddd',
              borderRadius: '8px',
              cursor: 'pointer',
              backgroundColor: selectedTask === task.task_id ? '#e3f2fd' : '#fff',
              transition: 'all 0.3s ease',
              position: 'relative'
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'start' }}>
              <div>
                <h4 style={{ 
                  margin: '0 0 10px 0',
                  color: selectedTask === task.task_id ? '#1976d2' : '#333'
                }}>
                  {task.name}
                </h4>
                <p style={{ 
                  fontSize: '14px', 
                  color: '#666', 
                  margin: '0 0 10px 0',
                  lineHeight: '1.5'
                }}>
                  {task.description}
                </p>
                <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
                  <span style={{
                    fontSize: '12px',
                    padding: '4px 8px',
                    backgroundColor: task.modality === 'fmri' ? '#4caf50' : '#ff9800',
                    color: 'white',
                    borderRadius: '4px'
                  }}>
                    {task.modality.toUpperCase()}
                  </span>
                  <span style={{
                    fontSize: '12px',
                    padding: '4px 8px',
                    backgroundColor: task.status === 'production' ? '#2196f3' : '#9e9e9e',
                    color: 'white',
                    borderRadius: '4px'
                  }}>
                    {task.status === 'production' ? 'Ready' : 'Development'}
                  </span>
                  {task.ready && (
                    <span style={{
                      fontSize: '12px',
                      padding: '4px 8px',
                      backgroundColor: '#4caf50',
                      color: 'white',
                      borderRadius: '4px'
                    }}>
                      ✓ Model Loaded
                    </span>
                  )}
                </div>
              </div>
              {selectedTask === task.task_id && (
                <div style={{
                  width: '24px',
                  height: '24px',
                  backgroundColor: '#1976d2',
                  borderRadius: '50%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: 'white',
                  fontSize: '16px'
                }}>
                  ✓
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
      <p style={{ fontSize: '13px', color: '#666', marginTop: '10px' }}>
        💡 Tip: Each task uses a different trained model and clinical interpretation patterns
      </p>
    </div>
  )
}

export default TaskSelector
