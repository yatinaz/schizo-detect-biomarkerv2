import React from 'react'

function RiskReport({ results }) {
  const { prediction, clinical_interpretation, task, task_name } = results
  
  // Get disease name from task (e.g., 'schizophrenia_fmri' -> 'schizophrenia')
  const diseaseName = task ? task.split('_')[0] : 'disease'
  const diseaseLabel = diseaseName.charAt(0).toUpperCase() + diseaseName.slice(1)
  
  // Determine risk level (binary classification - works for any disease)
  const getRiskLevel = () => {
    // Get the disease probability (not 'healthy')
    const diseaseProb = prediction.probabilities[diseaseName] || 
                       prediction.probabilities.schizophrenia || 
                       prediction.probabilities.parkinson || 0
    
    if (diseaseProb > 0.7) return 'high'
    if (diseaseProb > 0.4) return 'medium'
    return 'low'
  }

  const riskLevel = getRiskLevel()
  
  // Get probabilities dynamically
  const getProbabilities = () => {
    const probs = prediction.probabilities
    return Object.keys(probs).map(key => ({
      label: key.charAt(0).toUpperCase() + key.slice(1),
      value: probs[key]
    }))
  }

  return (
    <div className="results-section">
      <div style={{ 
        backgroundColor: '#f5f5f5', 
        padding: '15px', 
        borderRadius: '8px', 
        marginBottom: '20px' 
      }}>
        <h2 style={{ margin: 0, color: '#1976d2' }}>
          📊 {task_name || 'Analysis'} Results
        </h2>
      </div>

      {/* Approach 1: ML Model Prediction */}
      <div style={{ marginBottom: '40px' }}>
        <h3 style={{ 
          color: '#1976d2', 
          borderBottom: '2px solid #1976d2', 
          paddingBottom: '10px' 
        }}>
          🤖 Approach 1: Machine Learning Model
        </h3>
        <p style={{ fontSize: '14px', color: '#666', marginTop: '10px' }}>
          Neural network trained on FC features (data-driven binary prediction: Healthy vs {diseaseLabel})
        </p>
        
        <div className={`risk-card ${riskLevel}`} style={{ marginTop: '15px' }}>
          <h4>Prediction: {prediction.predicted_label.toUpperCase()}</h4>
          <p>Confidence: {(prediction.confidence * 100).toFixed(1)}%</p>
          
          <div style={{ marginTop: '15px' }}>
            <h5>Model Probabilities:</h5>
            <div style={{ display: 'flex', gap: '20px', marginTop: '10px', flexWrap: 'wrap' }}>
              {getProbabilities().map((prob, idx) => (
                <div key={idx}>
                  <strong>{prob.label}:</strong>{' '}
                  {(prob.value * 100).toFixed(1)}%
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* SHAP Model Evidence (if available) */}
      {clinical_interpretation.model_evidence && (
        <div style={{ marginBottom: '40px' }}>
          <h3 style={{ 
            color: '#7b1fa2', 
            borderBottom: '2px solid #7b1fa2', 
            paddingBottom: '10px' 
          }}>
            🔍 Model Explainability: Feature Importance Analysis
          </h3>
          <p style={{ fontSize: '14px', color: '#666', marginTop: '10px' }}>
            AI model's decision-making transparency: Top brain connections driving the prediction (using gradient-based saliency)
          </p>
          
          <div style={{ 
            padding: '20px', 
            background: '#f3e5f5', 
            borderRadius: '8px',
            marginTop: '15px',
            marginBottom: '20px'
          }}>
            <h5>Model Interpretation:</h5>
            <p style={{ fontSize: '14px', marginTop: '10px' }}>
              {clinical_interpretation.model_evidence.interpretation}
            </p>
          </div>

          {/* Top Features Table */}
          {clinical_interpretation.model_evidence.top_connections && 
           clinical_interpretation.model_evidence.top_connections.length > 0 && (
            <div>
              <h4>Top {clinical_interpretation.model_evidence.top_connections.length} Brain Connections (by Gradient Importance)</h4>
              <div style={{ 
                overflowX: 'auto',
                marginTop: '15px',
                border: '1px solid #ddd',
                borderRadius: '8px'
              }}>
                <table style={{ 
                  width: '100%', 
                  borderCollapse: 'collapse',
                  fontSize: '14px'
                }}>
                  <thead style={{ backgroundColor: '#7b1fa2', color: 'white' }}>
                    <tr>
                      <th style={{ padding: '12px', textAlign: 'left' }}>Rank</th>
                      <th style={{ padding: '12px', textAlign: 'left' }}>Brain Connection</th>
                      <th style={{ padding: '12px', textAlign: 'right' }}>FC Value</th>
                      <th style={{ padding: '12px', textAlign: 'right' }}>Importance</th>
                      <th style={{ padding: '12px', textAlign: 'center' }}>Literature Match</th>
                    </tr>
                  </thead>
                  <tbody>
                    {clinical_interpretation.model_evidence.top_connections.map((conn, idx) => {
                      // Find validation info
                      const validation = clinical_interpretation.model_evidence.literature_validation?.find(
                        v => v.connection === conn.connection
                      )
                      
                      return (
                        <tr key={idx} style={{ 
                          borderBottom: '1px solid #ddd',
                          backgroundColor: idx % 2 === 0 ? '#fafafa' : 'white'
                        }}>
                          <td style={{ padding: '12px', fontWeight: 'bold' }}>#{idx + 1}</td>
                          <td style={{ padding: '12px' }}>
                            <div>{conn.connection}</div>
                            <div style={{ fontSize: '12px', color: '#666', marginTop: '4px' }}>
                              {conn.roi_pair[0]} ↔ {conn.roi_pair[1]}
                            </div>
                          </td>
                          <td style={{ 
                            padding: '12px', 
                            textAlign: 'right',
                            color: '#555'
                          }}>
                            {conn.fc_value?.toFixed(4) || 'N/A'}
                          </td>
                          <td style={{ 
                            padding: '12px', 
                            textAlign: 'right',
                            fontWeight: 'bold',
                            color: conn.importance > 0 ? '#d32f2f' : '#1976d2'
                          }}>
                            {conn.importance > 0 ? '+' : ''}{conn.importance.toFixed(4)}
                          </td>
                          <td style={{ 
                            padding: '12px', 
                            textAlign: 'center'
                          }}>
                            {validation?.in_literature ? (
                              <span style={{ 
                                color: '#388e3c', 
                                fontWeight: 'bold',
                                backgroundColor: '#e8f5e9',
                                padding: '4px 8px',
                                borderRadius: '4px',
                                fontSize: '12px'
                              }}>
                                ✓ Validated
                              </span>
                            ) : (
                              <span style={{ 
                                color: '#f57c00', 
                                fontWeight: 'bold',
                                backgroundColor: '#fff3e0',
                                padding: '4px 8px',
                                borderRadius: '4px',
                                fontSize: '12px'
                              }}>
                                ⚡ Novel
                              </span>
                            )}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              
              {/* Legend */}
              <div style={{ 
                marginTop: '15px', 
                padding: '12px', 
                background: '#f5f5f5',
                borderRadius: '4px',
                fontSize: '13px'
              }}>
                <strong>Legend:</strong>
                <ul style={{ marginTop: '8px', marginBottom: '0', paddingLeft: '20px' }}>
                  <li><strong>FC Value:</strong> Functional connectivity strength for this connection in the patient</li>
                  <li><strong>Importance:</strong> Gradient × FC value - shows how much this connection influences the prediction. Positive = increases {diseaseLabel} risk, Negative = suggests healthy</li>
                  <li><strong>✓ Validated:</strong> Connection matches known literature patterns</li>
                  <li><strong>⚡ Novel:</strong> New finding not in current literature database (potential biomarker)</li>
                </ul>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Approach 2: Literature-Based Clinical Interpretation */}
      <div style={{ marginBottom: '40px' }}>
        <h3 style={{ 
          color: '#388e3c', 
          borderBottom: '2px solid #388e3c', 
          paddingBottom: '10px' 
        }}>
          📚 Literature-Based FC Pattern Analysis
        </h3>
        <p style={{ fontSize: '14px', color: '#666', marginTop: '10px' }}>
          Rule-based analysis using established {diseaseLabel} FC dysconnectivity patterns from neuroscience literature
        </p>
        
        {/* Clinical Interpreter Risk Scores */}
        <div style={{ 
          padding: '20px', 
          background: '#e8f5e9', 
          borderRadius: '8px',
          marginTop: '15px',
          marginBottom: '20px'
        }}>
          <h5>Clinical Risk Assessment:</h5>
          <div style={{ display: 'flex', gap: '20px', marginTop: '10px', flexWrap: 'wrap' }}>
            {Object.keys(clinical_interpretation.risk_scores).map((key, idx) => (
              <div key={idx}>
                <strong>{key.charAt(0).toUpperCase() + key.slice(1)} {key === 'healthy' ? 'Profile' : 'Risk'}:</strong>{' '}
                {(clinical_interpretation.risk_scores[key] * 100).toFixed(0)}%
              </div>
            ))}
          </div>
          <p style={{ fontSize: '12px', color: '#666', marginTop: '10px' }}>
            Based on {clinical_interpretation.total_patterns} detected {diseaseLabel}-associated pattern(s)
          </p>
        </div>
        
        <div style={{ 
          padding: '20px', 
          background: '#f5f5f5', 
          borderRadius: '8px',
          marginBottom: '20px'
        }}>
          <h4>Summary</h4>
          <p style={{ whiteSpace: 'pre-line' }}>
            {clinical_interpretation.summary}
          </p>
        </div>

        <div style={{ 
          padding: '20px', 
          background: '#e3f2fd', 
          borderRadius: '8px',
          marginBottom: '20px'
        }}>
          <h4>Recommendation</h4>
          <p>{clinical_interpretation.recommendation}</p>
        </div>

        {/* Detected Patterns - Disease-Specific */}
        {clinical_interpretation.total_patterns > 0 && (
          <div>
            <h4>Detected FC Dysconnectivity Patterns ({clinical_interpretation.total_patterns})</h4>
            
            {/* Render patterns for each disease category */}
            {Object.keys(clinical_interpretation.detected_patterns).map((diseaseKey, catIdx) => {
              const patterns = clinical_interpretation.detected_patterns[diseaseKey]
              if (patterns.length === 0) return null
              
              const diseaseTitle = diseaseKey.charAt(0).toUpperCase() + diseaseKey.slice(1)
              
              return (
                <div key={catIdx} className="pattern-list">
                  <h5 style={{ color: '#d32f2f' }}>
                    {diseaseTitle}-Associated Patterns ({patterns.length})
                  </h5>
                  {patterns.map((pattern, idx) => (
                    <div key={idx} className="pattern-item">
                      <strong>{pattern.pattern_name}</strong>
                      <p>{pattern.clinical_relevance}</p>
                      <div style={{ fontSize: '14px', color: '#666' }}>
                        <div>ROI Pair: {pattern.roi_pair[0]} ↔ {pattern.roi_pair[1]}</div>
                        <div>Z-score: {pattern.z_score.toFixed(2)}</div>
                        <div>Reference: {pattern.reference}</div>
                      </div>
                    </div>
                  ))}
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Disclaimer */}
      <div style={{ 
        marginTop: '30px', 
        padding: '15px', 
        background: '#fff3e0',
        borderLeft: '4px solid #ff9800',
        borderRadius: '4px'
      }}>
        <strong>⚠️ Important Disclaimer:</strong>
        <p style={{ marginTop: '10px', fontSize: '14px' }}>
          This system is a research prototype and should NOT be used for clinical diagnosis. 
          All predictions and interpretations are based on experimental models trained on 
          limited data. Clinical evaluation by qualified healthcare professionals is required 
          for any psychiatric assessment.
        </p>
      </div>
    </div>
  )
}

export default RiskReport
