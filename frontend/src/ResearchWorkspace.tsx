import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ArrowDownToLine, ArrowRight, Check, FlaskConical, Layers3, Network } from 'lucide-react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { request } from './api'

type Metrics = { accuracy?: number; precision?: number; recall?: number; f1?: number; false_positive_rate?: number; roc_auc?: number; confusion_matrix?: number[][] }
type Trial = { learning_rate?: number; C?: number; validation_bce?: number; best_validation_loss?: number; epochs?: number; iterations?: number }
type Experiment = {
  model_id: string; version: string; architecture: string; frames: number; size: number; sha256: string; manifest_sha256: string; threshold: number; metrics: Metrics | null
  history: { epoch: number; train_loss: number; validation_loss: number }[] | null
  metadata: { selection?: string; device?: string; validation_metrics?: Metrics; test_evaluated?: boolean; trials?: Trial[]; frozen_backbone_verified?: boolean } | null
  dataset: { videos: number; errors: number; splits: Record<string, number> } | null
  limitations?: string; evidence_available?: Record<string, boolean>
}
const keyOf = (e: Experiment) => `${e.model_id}@${e.version}`
const nameOf = (e: Experiment) => e.model_id === 'cnn_lstm' ? 'CNN–LSTM' : e.model_id === 'r3d_18' ? 'R3D–18' : e.model_id === 'c3d' ? 'C3D' : e.model_id
const percent = (n: number | undefined) => typeof n === 'number' && Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : 'Not measured'
function steps(e: Experiment) {
  if (e.architecture === 'cnn_lstm_regularized') return ['RGB sequence', 'Frozen MobileNet V3', 'LSTM / 32 units', 'Mean + last pooling', 'Binary head']
  if (e.architecture.startsWith('cnn_lstm')) return ['RGB sequence', 'MobileNet V3 Small', 'LSTM / 128 units', 'Binary head']
  if (e.architecture === 'r3d_linear') return ['RGB clip', 'Frozen R3D–18', 'Feature normalization', 'L2 logistic head']
  if (e.architecture === 'r3d_18') return ['RGB clip', 'Frozen R3D–18', '3D global pooling', 'Binary MLP']
  return ['RGB clip', '3D convolutions', 'Spatiotemporal pooling', 'Binary head']
}

export default function ResearchWorkspace() {
  const [selected, setSelected] = useState('')
  const evidence = useQuery({ queryKey: ['experiments'], queryFn: () => request<{ items: Experiment[] }>('/api/v1/experiments') })
  if (evidence.isLoading) return <div className="empty" role="status">Loading experiment evidence…</div>
  if (evidence.isError) return <div className="error" role="alert">Experiment evidence could not be loaded.</div>
  const items = evidence.data?.items ?? []
  if (!items.length) return <div className="empty">No registered trained experiments.</div>
  const e = items.find(item => keyOf(item) === selected) ?? [...items].reverse().find(item => item.model_id === 'r3d_18' && item.version.startsWith('rwf-')) ?? items[items.length - 1]
  const validation = e.metadata?.test_evaluated === false
  const metrics = validation ? e.metadata?.validation_metrics : e.metrics
  const matrix = metrics?.confusion_matrix
  const validMatrix = Array.isArray(matrix) && matrix.length === 2 && matrix.every(r => Array.isArray(r) && r.length === 2 && r.every(n => typeof n === 'number'))
  const downloads = ['metadata', 'history', 'validation'].filter(kind => e.evidence_available?.[kind] ?? (kind === 'metadata' ? !!e.metadata : kind === 'history' && !!e.history))
  return <div className="researchWorkspace">
    <aside className="experimentNavigator" aria-label="Select an experiment"><div className="researchNavHeading"><FlaskConical size={17}/><span>Experiment ledger</span><b>{items.length.toString().padStart(2, '0')}</b></div>
      {[...items].reverse().map(item => <button key={keyOf(item)} aria-pressed={keyOf(item) === keyOf(e)} className={`experimentChoice ${keyOf(item) === keyOf(e) ? 'selected' : ''}`} onClick={() => setSelected(keyOf(item))}><span className="experimentChoiceIcon">{item.architecture.startsWith('cnn_lstm') ? <Network size={19}/> : <Layers3 size={19}/>}</span><span><strong>{nameOf(item)}</strong><small>{item.version}</small><em>{item.metadata?.test_evaluated === false ? 'Internal validation' : 'Held-out evidence'}</em></span>{keyOf(item) === keyOf(e) && <ArrowRight size={15}/>}</button>)}
      <p className="ledgerNote">Original experiments stay visible. A new candidate does not overwrite an earlier result.</p>
    </aside>
    <div className="experimentCanvas">
      <section className="researchIntro"><div><div className="researchEyebrow">EXPERIMENT {String(items.indexOf(e) + 1).padStart(2, '0')} / {e.version.startsWith('rwf-') ? 'RWF–2000' : 'HOCKEY FIGHTS'}</div><h2>{nameOf(e)}<span> / evidence</span></h2><p>{e.metadata?.selection ?? 'Checkpoint selection was not recorded.'}</p></div><span className={`researchScope ${validation ? 'validation' : ''}`}>{validation ? 'Internal validation only' : 'Held-out evaluation'}</span></section>
      <div className="researchScopeNote">{validation ? 'These data guided model or threshold selection. They are not a new blind test result.' : 'Recorded test measurements for this immutable version. Compare models within the same dataset and evaluation protocol.'}</div>
      <section className="researchMetrics" aria-label="Measured evaluation results">{([['Accuracy', metrics?.accuracy], ['Recall', metrics?.recall], ['False-positive rate', metrics?.false_positive_rate], ['F1 score', metrics?.f1], ['Precision', metrics?.precision], ['ROC–AUC', metrics?.roc_auc]] as const).map(([label, value]) => <div key={label}><span>{label}</span><strong>{percent(value)}</strong><small>{validation ? 'Internal validation' : 'Recorded test'}</small></div>)}</section>
      <section className="panel architecturePanel"><div className="panelHead"><h3>The model, step by step</h3><span className="muted">{e.frames} frames · {e.size} × {e.size}px</span></div><div className="modelPipeline" aria-label="Actual model architecture">{steps(e).map((step, index) => <div key={step}><span>{String(index + 1).padStart(2, '0')}</span><strong>{step}</strong>{index < steps(e).length - 1 && <ArrowRight size={16}/>}</div>)}</div></section>
      <div className="researchChartGrid"><section className="panel researchCurve"><div className="panelHead"><div><h3>Learning behaviour</h3><p>Actual saved history · binary cross-entropy loss</p></div><span className="researchChartMark">BCE</span></div>{e.history?.length ? <><div className="chartLegend"><span>Training</span><span>Validation</span></div><div className="chart" role="img" aria-label="Measured training and validation BCE loss"><ResponsiveContainer width="100%" height="100%"><LineChart data={e.history} accessibilityLayer><CartesianGrid stroke="var(--line)" vertical={false} strokeDasharray="3 5"/><XAxis dataKey="epoch" stroke="var(--faint)" fontSize={10} tickLine={false} axisLine={false}/><YAxis stroke="var(--faint)" fontSize={10} tickLine={false} axisLine={false}/><Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line)', borderRadius: 9, fontSize: 11 }}/><Line name="Training BCE" dataKey="train_loss" stroke="var(--accent)" strokeWidth={2} dot={false}/><Line name="Validation BCE" dataKey="validation_loss" stroke="var(--warning)" strokeWidth={2} dot={false}/></LineChart></ResponsiveContainer></div></> : <div className="empty"><strong>No epoch curve recorded</strong><p>{e.architecture === 'r3d_linear' ? 'This regularized logistic head uses an L-BFGS solver. Inspect the recorded trials below.' : 'This experiment does not provide an epoch history.'}</p></div>}</section>
        <section className="panel researchConfusion"><div className="panelHead"><div><h3>Where it gets it wrong</h3><p>Actual rows / predicted columns</p></div></div>{validMatrix ? <><table className="researchMatrix"><caption className="srOnly">{validation ? 'Validation' : 'Test'} confusion matrix</caption><thead><tr><th>Actual / predicted</th><th>Nonviolent</th><th>Violent</th></tr></thead><tbody>{matrix.map((row, index) => <tr key={index}><th scope="row">{index === 0 ? 'Nonviolent' : 'Violent'}</th>{row.map((n, column) => <td key={column} className={index === column ? 'correct' : 'incorrect'}>{n}</td>)}</tr>)}</tbody></table><div className="matrixNote"><span><b>{matrix[0][1]}</b> false positives</span><span><b>{matrix[1][0]}</b> missed violent videos</span></div></> : <div className="empty">No measured confusion matrix.</div>}</section></div>
      <div className="researchLowerGrid"><section className="panel"><div className="panelHead"><h3>Data & protocol</h3><span className="researchChartMark">{e.dataset?.videos ?? '—'} VIDEOS</span></div><div className="partitionList">{['train', 'validation', 'test'].map((split, index) => <div key={split}><span><i className={`partitionDot partition-${index}`}/>{split === 'train' ? 'Training' : split === 'validation' ? 'Internal validation' : 'Reserved test'}</span><strong>{e.dataset?.splits[split]?.toLocaleString() ?? 'Not recorded'}</strong></div>)}</div><div className="researchFacts"><span>Threshold <strong>{e.threshold.toFixed(2)}</strong></span><span>Runtime <strong>{e.metadata?.device ?? 'Not recorded'}</strong></span><span>Decode errors <strong>{e.dataset?.errors ?? 'Not recorded'}</strong></span></div>{e.metadata?.frozen_backbone_verified && <p className="verifiedEvidence"><Check size={15}/> Frozen backbone tensors verified against their source</p>}</section>
        <section className="panel"><div className="panelHead"><h3>Reproducible evidence</h3></div><div className="evidenceDownloads">{downloads.map(kind => <a key={kind} href={`/api/v1/experiments/${encodeURIComponent(e.model_id)}/${encodeURIComponent(e.version)}/evidence/${kind}`} download><span><strong>{kind === 'validation' ? 'Validation predictions' : kind === 'history' ? 'Training history' : 'Experiment metadata'}</strong><small>Recorded JSON evidence</small></span><ArrowDownToLine size={18}/></a>)}</div><details className="researchHashes"><summary>Artifact & manifest fingerprints</summary><span>Artifact SHA–256</span><code>{e.sha256}</code><span>Manifest SHA–256</span><code>{e.manifest_sha256}</code></details></section></div>
      {!!e.metadata?.trials?.length && <section className="panel researchTrials"><div className="panelHead"><h3>Recorded selection trials</h3><span className="muted">Selected by validation loss</span></div><div className="tableScroll"><table className="dataTable"><thead><tr><th>Setting</th><th>Best validation BCE</th><th>Epochs / solver iterations</th></tr></thead><tbody>{e.metadata.trials.map((trial, index) => <tr key={index}><td>{trial.C !== undefined ? `L2 / C = ${trial.C}` : `Learning rate ${trial.learning_rate}`}</td><td>{(trial.validation_bce ?? trial.best_validation_loss)?.toFixed(4) ?? 'Not recorded'}</td><td>{trial.epochs ?? trial.iterations ?? 'Not recorded'}</td></tr>)}</tbody></table></div></section>}
      <p className="researchLimitations">{e.limitations ?? 'No additional limitations were recorded.'}</p>
    </div>
  </div>
}
