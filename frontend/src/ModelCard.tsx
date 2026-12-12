import { FlaskConical, Layers3, Network, Timer } from 'lucide-react'
import type { Model } from './api'

function percentage(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value) ? `${(value*100).toFixed(1)}%` : 'Unavailable'
}

export default function ModelCard({model}:{model:Model}) {
  const title = model.id==='cnn_lstm'?'CNN-LSTM':model.id==='c3d'?'3D CNN':model.id==='r3d_18'?'R3D-18':model.id==='mock'?'Mock detector':model.id
  const displayMetrics = model.validation_candidate ? model.validation_metrics ?? model.metrics : model.metrics
  const matrix = displayMetrics?.confusion_matrix
  const validMatrix = Array.isArray(matrix) && matrix.length===2 && matrix.every(row=>Array.isArray(row)&&row.length===2&&row.every(cell=>typeof cell==='number'))
  const latency = displayMetrics?.latency_ms
  const mean = latency && typeof latency==='object' && 'mean' in latency ? latency.mean : undefined
  const Icon = model.id==='cnn_lstm'?Network:model.id==='c3d'||model.id==='r3d_18'?Layers3:FlaskConical
  return <section className="panel model">
    <div className="modelCardTop"><div className="modelIcon"><Icon size={22}/></div><span className={`pill ${model.available?'green':''}`}>{model.available?(model.mode==='synthetic'?'Synthetic demo':model.validation_candidate?'Validation candidate':'Available'):'Unavailable'}</span></div>
    <h3>{title}</h3><span className="modelVersion">{model.version ?? 'No artifact registered'}</span>
    {model.mode==='synthetic' ? <p>Deterministic synthetic scores for pipeline demonstrations. No detection performance is measured.</p> : <p>{model.error ?? 'Experimental video classification model. Human review is required.'}</p>}
    <p className="modelEvaluationLabel">{model.validation_candidate?'Internal validation only · not a test result':model.mode==='synthetic'?'Synthetic pipeline demonstration':'Held-out evaluation'}</p>
    <div className="modelMetrics">{['accuracy','precision','recall','f1'].map(key=><div key={key}><span>{key==='f1'?'F1 score':key}</span><strong>{percentage(displayMetrics?.[key])}</strong></div>)}</div>
    {validMatrix && <div className="confusion"><h4>Confusion matrix</h4><p>Rows: actual label. Columns: predicted label.</p><table><caption className="srOnly">{title} {model.validation_candidate?'validation':'held-out'} evaluation counts</caption><thead><tr><th scope="col">Actual / predicted</th><th scope="col">Nonviolent</th><th scope="col">Violent</th></tr></thead><tbody>{matrix.map((row,index)=><tr key={index}><th scope="row">{index===0?'Nonviolent':'Violent'}</th>{row.map((value:number,column:number)=><td key={column} className={index===column?'correctCell':''}>{value}</td>)}</tr>)}</tbody></table></div>}
    <div className="modelTiming"><Timer size={14}/><span>Mean inference</span><strong>{typeof mean==='number'?`${mean.toFixed(1)} ms`:'Unavailable'}</strong></div>
    {model.mode!=='synthetic' && <details className="experimentDetails"><summary><FlaskConical size={14}/> Experiment details</summary><dl><dt>Threshold</dt><dd>{model.threshold ?? 'Unavailable'}</dd><dt>Hardware</dt><dd>{model.hardware ?? 'Unavailable'}</dd><dt>Dataset version</dt><dd>{model.dataset_version ?? 'Unavailable'}</dd><dt>False-positive rate</dt><dd>{percentage(displayMetrics?.false_positive_rate)}</dd></dl><p>{model.limitations ?? 'No verified evaluation report has been registered.'}</p></details>}
  </section>
}
