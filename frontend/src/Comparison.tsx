import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api, request, type Video } from './api'
import Pagination from './Pagination'

const ScoreChart=lazy(()=>import('./ScoreChart'))
type JobRef={id:string;model_id:string;model_version:string}
export default function Comparison() {
  const [offset,setOffset]=useState(0)
  const [search,setSearch]=useState('')
  const [selectedVideo,setSelectedVideo]=useState<Video | null>(null)
  const [left,setLeft]=useState('')
  const [right,setRight]=useState('')
  const [jobs,setJobs]=useState<JobRef[]>([])
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const player=useRef<HTMLVideoElement>(null)
  const videos=useQuery({queryKey:['comparisonVideos',offset,search],queryFn:()=>api.videos(offset,search)})
  const video=selectedVideo?.id ?? ''
  const visibleVideos=videos.data?.items ?? []
  const videoOptions=selectedVideo && !visibleVideos.some(item=>item.id===video)
    ? [selectedVideo, ...visibleVideos] : visibleVideos
  const models=useQuery({queryKey:['models'],queryFn:api.models})
  const available=models.data?.items.filter(m=>m.available) ?? []
  useEffect(()=>{
    const trained=models.data?.items.filter(m=>m.available&&m.mode==='trained') ?? []
    const first=trained.find(m=>m.id==='cnn_lstm'&&m.version==='rwf-transfer-validation-v1') ?? trained.find(m=>m.id==='cnn_lstm') ?? trained[0]
    const second=trained.find(m=>m.id==='r3d_18'&&m.version==='rwf-transfer-validation-v1') ?? trained.find(m=>m.id==='c3d'&&m.version==='rwf-source-group-baseline-v1') ?? trained.find(m=>m.id!==first?.id)
    if(!left&&first)setLeft(`${first.id}@${first.version}`)
    if(!right&&second)setRight(`${second.id}@${second.version}`)
  },[models.data,left,right])
  return <><section className="panel compareSetup"><div className="panelHead"><h2>Same-video comparison</h2><span className="muted">Identical clip windows / model-specific thresholds</span></div><div className="comparisonFields"><label>Find footage<input value={search} onChange={e=>{setSearch(e.target.value);setOffset(0)}} placeholder="Search filename..."/></label><label>Video<select value={video} disabled={busy} onChange={e=>{setSelectedVideo(videoOptions.find(item=>item.id===e.target.value) ?? null);setJobs([]);setError('')}}><option value="">Select a video</option>{videoOptions.map(v=><option key={v.id} value={v.id}>{v.filename}</option>)}</select></label>{[left,right].map((value,index)=><label key={index}>Detector {index+1}<select value={value} disabled={busy} onChange={e=>(index===0?setLeft:setRight)(e.target.value)}><option value="">Select a detector</option>{available.map(m=><option key={`${m.id}@${m.version}`} value={`${m.id}@${m.version}`}>{m.id} / {m.version}{m.mode==='synthetic'?' (synthetic)':''}</option>)}</select></label>)}</div><Pagination offset={offset} total={videos.data?.total ?? 0} pageSize={20} onChange={setOffset}/><div className="compareRun"><p>Scores are uncalibrated and may not be directly comparable as probabilities.</p><button className="primary" disabled={busy||!video||!left||!right||left===right} onClick={async()=>{setBusy(true);setError('');try{const selected=[left,right].map(key=>{const m=available.find(model=>`${model.id}@${model.version}`===key)!;return {model_id:m.id,model_version:m.version}});const result=await request<{jobs:JobRef[]}>('/api/v1/comparisons',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({video_id:video,models:selected})});setJobs(result.jobs)}catch(e){setError(e instanceof Error?e.message:'Comparison failed')}finally{setBusy(false)}}}>{busy?'Submitting...':'Run both analyses'}</button></div>{error&&<p className="error" role="alert">{error}</p>}</section>{video&&<video className="comparisonPlayer" key={video} ref={player} controls preload="metadata" src={`/api/v1/videos/${video}/content`}/>}<div className="twoColumns">{jobs.map(job=><Result key={job.id} job={job} onSeek={time=>{if(player.current)player.current.currentTime=time}}/>)}</div>{!jobs.length&&<div className="empty"><strong>Choose footage and two detectors</strong><p>Both analyses run asynchronously. Their score timelines and incident intervals will appear side by side.</p></div>}</>
}

function Result({job,onSeek}:{job:JobRef;onSeek:(time:number)=>void}) {
  const state=useQuery({queryKey:['compareJob',job.id],queryFn:()=>api.job(job.id),refetchInterval:query=>['COMPLETED','FAILED','CANCELLED'].includes(query.state.data?.status ?? '')?false:2000})
  const completed=state.data?.status==='COMPLETED'
  const scores=useQuery({queryKey:['compareScores',job.id],queryFn:()=>api.predictions(job.id),enabled:completed,staleTime:Infinity})
  const incidents=useQuery({queryKey:['compareIncidents',job.id],queryFn:()=>api.analysisIncidents(job.id),enabled:completed})
  const points=scores.data?.items ?? []
  const mean=points.length?points.reduce((sum,p)=>sum+p.latency_ms,0)/points.length:null
  return <section className="panel"><div className="panelHead"><h2>{job.model_id} / {job.model_version}</h2><span>{state.data?.status ?? 'Loading...'}</span></div>{job.model_id==='mock'&&<p className="inlineCaution">Synthetic demonstration scores</p>}{state.isError&&<p className="error">Could not load analysis.</p>}{state.data?.error&&<p className="error">{state.data.error}</p>}<div className="settingRow"><span>Progress</span><strong>{Math.round((state.data?.progress ?? 0)*100)}%</strong></div><div className="settingRow"><span>Threshold</span><strong>{String(state.data?.config.threshold ?? '--')}</strong></div><div className="settingRow"><span>Mean clip inference</span><strong>{mean===null?'Pending':`${mean.toFixed(1)} ms`}</strong></div>{completed&&<><Suspense fallback={<p>Loading chart...</p>}><ScoreChart data={points} threshold={Number(state.data?.config.threshold ?? .5)}/></Suspense><div className="comparisonIntervals">{incidents.data?.length?incidents.data.map(i=><button className="secondary" key={i.id} onClick={()=>onSeek(i.start_seconds)}>{i.start_seconds.toFixed(1)}–{i.end_seconds.toFixed(1)}s / score {i.max_score.toFixed(2)}</button>):<p>No incident intervals detected.</p>}</div><a className="reportLink" href={`/api/v1/analyses/${job.id}/report`} target="_blank" rel="noreferrer">Open analysis report ↗</a></>}</section>
}
