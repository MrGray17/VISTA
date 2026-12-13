import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Activity, AlertTriangle, ArrowUpRight, Check, ChevronRight, CirclePlay, Film, GitCompareArrows, LayoutDashboard, Settings2, Shield, Sun, Moon, Upload, X, Search} from 'lucide-react'
import ReviewDialog from './ReviewDialog'
import ModelCard from './ModelCard'
import Pagination from './Pagination'
import UploadZone from './UploadZone'
import VistaMark from './VistaMark'
import FootageShelf from './FootageShelf'
import { api, type Incident, type Job, type Video } from './api'

const Comparison = lazy(()=>import('./Comparison'))
const Experiments = lazy(()=>import('./Experiments'))
const ActivityChart = lazy(() => import('./ActivityChart'))
const Analytics = lazy(() => import('./Analytics'))
const ScoreChart = lazy(() => import('./ScoreChart'))

type Page = 'overview' | 'videos' | 'incidents' | 'models' | 'settings' | 'analytics' | 'compare' | 'experiments'
const formatTime = (seconds: number) => `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${Math.floor(seconds % 60).toString().padStart(2, '0')}`
const activeJob = (job: Job) => job.status === 'PENDING' || job.status === 'PROCESSING'

export default function App() {
  const [page, setPage] = useState<Page>(()=>{const value=window.location.hash.slice(1);return ['overview','videos','incidents','models','settings','analytics','compare','experiments'].includes(value)?value as Page:'overview'})
  const [theme,setTheme] = useState(()=>{try{return localStorage.getItem('vista.appearance.v2')==='dark'?'dark':'light'}catch{return 'light'}})
  useEffect(()=>{window.location.hash=page},[page])
  useEffect(()=>{const update=()=>{const value=window.location.hash.slice(1);if(['overview','videos','incidents','models','settings','analytics','compare','experiments'].includes(value))setPage(value as Page)};window.addEventListener('hashchange',update);return ()=>window.removeEventListener('hashchange',update)},[])
  useEffect(()=>{try{localStorage.setItem('vista.appearance.v2',theme)}catch{/* Theme still works when persistence is unavailable. */}},[theme])
  const [selected, setSelected] = useState<Video | null>(null)
  const [reviewDraft,setReviewDraft]=useState<{id:string;status:string}|null>(null)
  const [selectedJobId,setSelectedJobId] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [modelKey, setModelKey] = useState('')
  const [reviewFilter, setReviewFilter] = useState('ALL')
  const [videoOffset,setVideoOffset] = useState(0)
  const [incidentOffset,setIncidentOffset] = useState(0)
  const [jobOffset,setJobOffset] = useState(0)
  const [threshold, setThreshold] = useState(0.7)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [noticeError,setNoticeError] = useState(false)
  const [uploading,setUploading] = useState(false)
  const player = useRef<HTMLVideoElement>(null)
  const videoDetail = useRef<HTMLElement>(null)
  const overviewUpload = useRef<HTMLInputElement>(null)
  const seekTarget = useRef<{ videoId: string; seconds: number } | null>(null)
  const client = useQueryClient()
  const isOverview = page === 'overview'
  const isLibrary = page === 'videos'
  const stats = useQuery({ queryKey: ['stats'], queryFn: api.stats, refetchInterval: isOverview ? 3000 : 15000 })
  const videos = useQuery({ queryKey: ['videos',videoOffset,search], queryFn: ()=>api.videos(videoOffset,search), enabled:isLibrary, refetchInterval:15000 })
  const overviewVideos = useQuery({queryKey:['videos',0,''],queryFn:()=>api.videos(0,''),enabled:isOverview,refetchInterval:15000})
  const jobs = useQuery({ queryKey: ['jobs'], queryFn: ()=>api.jobs(), enabled:isOverview, refetchInterval:query=>query.state.data?.items.some(activeJob) || stats.data?.active ? 3000 : 10000 })
  const incidents = useQuery({ queryKey: ['incidents',incidentOffset,reviewFilter], queryFn: ()=>api.incidents(incidentOffset,reviewFilter==='ALL'?undefined:reviewFilter), enabled:page==='incidents', refetchInterval:5000 })
  const alerts = useQuery({ queryKey: ['alerts'], queryFn: api.alerts, enabled:isOverview, refetchInterval:5000 })
  const system = useQuery({queryKey:['system'],queryFn:api.system,refetchInterval:isOverview || page==='settings' ? 5000 : 15000})
  const models = useQuery({ queryKey: ['models'], queryFn: api.models, enabled:isOverview || isLibrary || page==='models' })
  useEffect(()=>{
    if(modelKey || !models.data)return
    const available=models.data.items.filter(model=>model.available)
    const preferred=available.find(model=>model.id==='r3d_18'&&model.version==='rwf-transfer-validation-v1')
      ?? available.find(model=>model.id==='cnn_lstm'&&model.version==='rwf-transfer-validation-v1')
      ?? available.find(model=>model.id==='c3d'&&model.version==='rwf-source-group-baseline-v1')
      ?? available.find(model=>model.mode==='trained') ?? available[0]
    if(preferred){setModelKey(`${preferred.id}@${preferred.version}`);setThreshold(preferred.threshold ?? .7)}
  },[models.data,modelKey])
  const videoJobs = useQuery({queryKey:['videoJobs',selected?.id,jobOffset],queryFn:()=>api.jobs(selected!.id,jobOffset),enabled:isLibrary && !!selected,refetchInterval:query=>query.state.data?.items.some(activeJob) ? 3000 : 10000})
  const requestedJob = useQuery({queryKey:['job',selectedJobId],queryFn:()=>api.job(selectedJobId!),enabled:isLibrary && !!selectedJobId,refetchInterval:query=>query.state.data && activeJob(query.state.data) ? 3000 : false})
  useEffect(()=>{if(videos.data && videoOffset>0 && videoOffset>=videos.data.total)setVideoOffset(Math.max(0,Math.floor((videos.data.total-1)/20)*20))},[videos.data?.total,videoOffset])
  useEffect(()=>{if(incidents.data && incidentOffset>0 && incidentOffset>=incidents.data.total)setIncidentOffset(Math.max(0,Math.floor((incidents.data.total-1)/20)*20))},[incidents.data?.total,incidentOffset])
  const allVideos = (isOverview ? overviewVideos.data : isLibrary ? videos.data : undefined)?.items ?? []
  const allJobs = jobs.data?.items ?? []
  const allIncidents = incidents.data?.items ?? []
  const selectedJob = selectedJobId ? (requestedJob.data?.video_id===selected?.id && requestedJob.data?.status==='COMPLETED' ? requestedJob.data : undefined) : videoJobs.data?.items.find(j=>j.status==='COMPLETED')
  const visibleIncidents = allIncidents.filter(i=>reviewFilter==='ALL'||i.review_status===reviewFilter)
  const jobIncidents = useQuery({queryKey:['jobIncidents',selectedJob?.id],queryFn:()=>api.analysisIncidents(selectedJob!.id),enabled:isLibrary && !!selectedJob,refetchInterval:15000})
  const analysisIncidents = jobIncidents.data ?? []
  const predictions = useQuery({queryKey:['predictions',selectedJob?.id],queryFn:()=>api.predictions(selectedJob!.id),enabled:isLibrary && !!selectedJob,staleTime:Infinity})
  const chosenModel = models.data?.items.find(m => `${m.id}@${m.version}` === modelKey)
  const selectedVideoId = selected?.id
  useEffect(() => {
    if (isLibrary && selectedVideoId && window.matchMedia('(max-width: 1000px)').matches) {
      videoDetail.current?.focus()
    }
  }, [isLibrary, selectedVideoId])
  const currentJob = selectedJobId && requestedJob.data?.video_id === selected?.id ? requestedJob.data : undefined
  const activity = stats.data?.activity.map(point => ({
    date: new Date(`${point.date}T00:00:00Z`).toLocaleDateString(undefined, {weekday: 'short', timeZone: 'UTC'}),
    count: point.count,
  })) ?? []

  async function action(task: () => Promise<unknown>, success: string) {
    setBusy(true); setMessage(''); setNoticeError(false)
    try {
      await task(); setMessage(success)
      await client.invalidateQueries()
    } catch (error) { setNoticeError(true); setMessage(error instanceof Error ? error.message : 'Operation failed') }
    finally { setBusy(false) }
  }

  function openVideo(video: Video) {
    if (video.id !== selected?.id) setJobOffset(0)
    if (seekTarget.current?.videoId !== video.id) seekTarget.current = null
    setSelected(video)
    setPage('videos')
  }
  async function openIncident(incident: Incident) {
    const video = selected?.id === incident.video_id ? selected : await api.video(incident.video_id)
    setSelectedJobId(incident.job_id)
    if (selected?.id === video.id && player.current && player.current.readyState > 0) {
      seekTarget.current = null
      player.current.currentTime = incident.start_seconds
    } else {
      seekTarget.current = { videoId: video.id, seconds: incident.start_seconds }
    }
    openVideo(video)
  }
  function seek(incident: Incident) {
    void action(() => openIncident(incident), 'Incident opened')
  }

  const nav = [
    {id:'overview' as const,label:'Overview',icon:LayoutDashboard},
    {id:'videos' as const,label:'Video library',icon:Film},
    {id:'incidents' as const,label:'Incident review',icon:AlertTriangle},
    {id:'compare' as const,label:'Compare video',icon:GitCompareArrows},
    {id:'analytics' as const,label:'Analytics',icon:Activity},
    {id:'experiments' as const,label:'Experiments',icon:Shield},
    {id:'models' as const,label:'Models',icon:Shield},
    {id:'settings' as const,label:'Settings',icon:Settings2},
  ]
  const title = nav.find(item=>item.id===page)?.label ?? 'Overview'
  const openJob = (job:Job) => {setSelectedJobId(job.id);void action(async()=>openVideo(await api.video(job.video_id)),'Analysis opened')}
  const upload = (file: File) => {
    if (busy) return
    setUploading(true)
    void action(async () => {
      const video = await api.upload(file)
      setSelectedJobId(null)
      setSearch('')
      setVideoOffset(0)
      openVideo(video)
    }, 'Video is ready. Select Run analysis to continue.').finally(() => setUploading(false))
  }

  function runAnalysis() {
    if (!selected || !chosenModel?.available) return
    void action(async () => {
      const job = await api.analyze(selected.id, chosenModel.id, chosenModel.version, threshold)
      client.setQueryData(['job', job.id], job)
      setSelectedJobId(job.id)
      setJobOffset(0)
    }, 'Analysis started. Results will appear below when it finishes.')
  }

  return <div className={`app ${theme}`}>
    <a className="skipLink" href="#main-content">Skip to content</a>
    <aside className="sidebar">
      <a href="#overview" className="brand" title="Vista overview"><VistaMark className="brandmark"/><strong>vista<span>AI</span></strong></a>
      <nav aria-label="Main navigation">{nav.map((item, index) => <div className={index===4?'navGroupStart':undefined} key={item.id}>
        <button aria-current={page===item.id?'page':undefined} className={`nav ${page===item.id?'active':''}`} onClick={()=>setPage(item.id)}>
          <item.icon size={18}/><span>{item.label}</span>
        </button>
      </div>)}</nav>
      <div className="sidebottom"><span className={`healthdot ${system.data?.worker_recently_seen?'':'offline'}`}/><span>{system.data?.worker_recently_seen?'Worker online':'Worker unavailable'}</span><button aria-label="Open system settings" onClick={()=>setPage('settings')}><Settings2 size={15}/></button></div>
    </aside>
    <div className="appBody">
      <header className="topbar"><div className="breadcrumbs"><span>VISTA</span><span className="breadcrumbDivider">/</span><strong>{title}</strong></div><div className="topbarActions"><span className="environmentTag"><span/> LOCAL WORKSPACE</span><button className="iconButton" aria-label={`Switch to ${theme==='dark'?'light':'dark'} theme`} onClick={()=>setTheme(theme==='dark'?'light':'dark')}>{theme==='dark'?<Sun size={17}/>:<Moon size={17}/>}</button><button className="iconButton" aria-label="Open incident review" onClick={()=>setPage('incidents')}><AlertTriangle size={17}/></button></div></header>
      <main id="main-content" tabIndex={-1}>
        <div className="pageHeading">
          <div><h1>{title}</h1><p>{({overview:'Open a recording, run a detector, or review a flagged sequence.',videos:'Upload footage and inspect analysis results.',incidents:'Review flagged sequences and record your decision.',models:'Registered detectors and their measured evaluation results.',analytics:'Activity measured from your workspace.',settings:'Runtime availability and workspace preferences.',compare:'Run two detectors on the same recording.',experiments:'Training results, test data and downloadable evidence.'})[page]}</p></div>
        </div>
        {message&&<div className={`notice ${noticeError?'error':'successNotice'}`} role={noticeError?'alert':'status'}><span>{message}</span><button className="iconButton" aria-label="Dismiss notification" onClick={()=>setMessage('')}><X size={15}/></button></div>}
        {(stats.isError || (isLibrary && videos.isError) || (isOverview && jobs.isError) || (page==='incidents' && incidents.isError))&&<div className="error" role="alert">The workspace could not be refreshed. Check the API connection and try again.</div>}

        {page==='overview'&&<>
          <section className="workflow" aria-labelledby="workflow-title">
            <div className="workflowIntro"><h2 id="workflow-title">Analyze a video</h2><p>Vista flags possible incidents for you to review.</p></div>
            <ol className="workflowSteps">
              <li><span className="workflowIcon"><Upload size={19}/></span><h3>Add a recording</h3><p>Choose a video from your computer.</p>
                <button className="primary" disabled={busy} onClick={()=>overviewUpload.current?.click()}>{uploading?'Preparing video…':'Upload video'}</button>
                <input ref={overviewUpload} type="file" hidden accept=".mp4,.avi,.mov,.mkv,.webm" aria-label="Choose video for upload" onChange={event=>{
                  const file=event.target.files?.[0]
                  if(file)upload(file)
                  event.target.value=''
                }}/>
              </li>
              <li><span className="workflowIcon"><CirclePlay size={19}/></span><h3>Run analysis</h3><p>Open a video and let Vista scan it for possible incidents.</p><button className="secondary" onClick={()=>setPage('videos')}>Open video library <ArrowUpRight size={14}/></button></li>
              <li><span className="workflowIcon"><Check size={19}/></span><h3>Check the results</h3><p>Watch each flagged clip and confirm or reject the alert.</p><button className="secondary" onClick={()=>setPage('incidents')}>Review incidents <ArrowUpRight size={14}/></button></li>
            </ol>
          </section>
          <FootageShelf loading={overviewVideos.isPending} videos={overviewVideos.data?.items ?? []} onOpen={video=>{setSelectedJobId(null);openVideo(video)}} onBrowse={()=>{setSearch('');setVideoOffset(0);setPage('videos')}}/>
          <section className="statgrid" aria-label="Workspace statistics">{[
            ['Videos',stats.data?.videos,'videos'],
            ['Completed analyses',stats.data?.completed,'videos'],
            ['Active jobs',stats.data?.active,'settings'],
            ['Detected incidents',stats.data?.incidents,'incidents'],
          ].map(([label,value,target])=><button type="button" className="stat" key={String(label)} onClick={()=>setPage(target as Page)}><span>{label}</span><strong>{typeof value==='number'?value:'--'}</strong><ArrowUpRight size={16} aria-hidden="true"/></button>)}</section>
          <div className="overviewGrid"><section className="panel activityPanel"><div className="panelHead"><div><h2>Incident activity</h2><p>Daily detections, including synthetic demonstrations</p></div><span className="periodLabel">Last 7 days</span></div><Suspense fallback={<Empty text="Loading activity..."/>}><ActivityChart data={activity}/></Suspense></section><section className="panel statusPanel"><div className="panelHead"><h2>System status</h2><button className="textButton" onClick={()=>setPage('settings')} aria-label="View system settings"><ArrowUpRight size={15}/></button></div><div className="systemRow"><span>API</span><StatusLabel status={stats.isLoading?'CHECKING':stats.isError?'UNAVAILABLE':'CONNECTED'}/></div><div className="systemRow"><span>Analysis worker</span><StatusLabel status={system.data?.worker_recently_seen?'CONNECTED':'UNAVAILABLE'}/></div><div className="systemRow"><span>Available detectors</span><strong>{models.data?.items.filter(m=>m.available).length ?? '--'}</strong></div><div className="systemRow"><span>Storage remaining</span><strong>{system.data?`${(system.data.storage.free_bytes/1024**3).toFixed(1)} GB`:'--'}</strong></div><div className="systemNote"><Shield size={14}/><span>Detections require human verification.</span></div></section></div>
          <div className="overviewLower"><section className="panel"><div className="panelHead"><h2>Recent analyses</h2><button className="textButton" onClick={()=>setPage('videos')}>Open library <ArrowUpRight size={14}/></button></div><JobTable jobs={allJobs.slice(0,6)} videos={allVideos} onOpen={openJob} loading={jobs.isLoading}/></section><section className="panel"><div className="panelHead"><h2>Review notifications</h2><button className="textButton" onClick={()=>setPage('incidents')}>View queue <ArrowUpRight size={14}/></button></div>{alerts.data?.items.length?alerts.data.items.slice(0,5).map(alert=><div className={`alertRow ${alert.read?'isRead':''}`} key={alert.id}><span className="alertMarker"/><div><strong>{alert.model_id==='mock'?'Synthetic sequence flagged for review':'Sequence flagged for review'}</strong><small>{new Date(alert.created_at).toLocaleString()}</small></div><button className="textButton" onClick={()=>{void action(async()=>openIncident(await api.incident(alert.incident_id)),'Incident opened')}}>Open</button>{!alert.read&&<button className="iconButton" aria-label="Mark notification read" onClick={()=>{void action(()=>api.read(alert.id),'Notification marked read')}}><Check size={14}/></button>}</div>):<Empty text="No notifications" detail="New detections will appear here for review."/>}</section></div>
        </>}

        {page==='videos'&&<>
          <UploadZone busy={uploading} onUpload={upload}/>
          <div className="library"><section className="panel libraryList"><div className="panelHead"><h2>Footage <span className="count">{videos.data?.total ?? 0}</span></h2></div><div className="searchField"><Search size={15}/><input placeholder="Search filename..." aria-label="Search video library" value={search} onChange={e=>{setSearch(e.target.value);setVideoOffset(0)}}/></div>{allVideos.length?allVideos.map(video=><button className={`videoRow ${selected?.id===video.id?'selected':''}`} key={video.id} onClick={()=>{setSelectedJobId(null);openVideo(video)}}><span className="videoIcon"><Film size={19}/></span><span><strong>{video.filename}</strong><small>{formatTime(video.duration)} / {video.width} x {video.height}</small></span><ChevronRight size={14}/></button>):<Empty text={videos.isLoading?'Loading footage...':'No videos found'} detail="Upload a video or try a different filename."/>}<Pagination offset={videoOffset} total={videos.data?.total ?? 0} pageSize={20} onChange={setVideoOffset} busy={videos.isFetching}/></section>
          <section className="panel detail focusPath" ref={videoDetail} tabIndex={-1} aria-label="Video inspector">{selected?<>
            <div className="panelHead"><div className="selectedTitle"><Film size={16}/><h2>{selected.filename}</h2></div><button className="textButton dangerText" disabled={busy} onClick={()=>{if(window.confirm('Delete this video and all associated analyses and incidents?'))void action(async()=>{await api.remove(selected.id);setSelected(null)},'Video deleted')}}>Delete video</button></div>
            <video key={selected.id} ref={player} controls preload="metadata" onLoadedMetadata={event=>{
              const target = seekTarget.current
              if (target?.videoId === selected.id) {
                event.currentTarget.currentTime = target.seconds
                seekTarget.current = null
              }
            }} src={`/api/v1/videos/${selected.id}/content`}/>
            <div className="videoMeta"><span>{formatTime(selected.duration)} duration</span><span>{selected.width} x {selected.height}</span><span>Uploaded {new Date(selected.created_at).toLocaleDateString()}</span></div>
            <section className="analysisGuide" aria-labelledby="analysis-guide-title">
              <div><h3 id="analysis-guide-title">Scan this video</h3><p>{chosenModel?.mode==='synthetic'?'The selected demo generates synthetic results.':'Vista marks moments to review. You decide what happened.'}</p></div>
              <button className="primary" disabled={busy || !chosenModel?.available || !!(currentJob && activeJob(currentJob))} onClick={runAnalysis}><CirclePlay size={17}/> Run analysis</button>
              <details><summary>Analysis settings</summary>
                <div className="analysisSetup">
                  <label>Detector<select value={modelKey} onChange={event=>{
                    const key=event.target.value
                    setModelKey(key)
                    const model=models.data?.items.find(item=>`${item.id}@${item.version}`===key)
                    setThreshold(model?.threshold ?? .7)
                  }}>{models.data?.items.map(model=><option key={`${model.id}@${model.version}`} value={`${model.id}@${model.version}`} disabled={!model.available}>{model.id} {model.version} {model.mode==='synthetic'?'(synthetic)':''} {!model.available?'(unavailable)':''}</option>)}</select></label>
                  <label>Score threshold<input type="number" min="0" max="1" step="0.01" value={threshold} onChange={event=>setThreshold(Number(event.target.value))}/></label>
                </div>
                {chosenModel?.limitations&&<p className="inlineCaution">{chosenModel.limitations}</p>}
              </details>
              {currentJob && activeJob(currentJob) && <p role="status" className="analysisProgress">{currentJob.status==='PENDING'?'Waiting for the analysis worker.':`Scanning video · ${Math.round(currentJob.progress*100)}% complete`}</p>}
              {currentJob && ['FAILED','CANCELLED'].includes(currentJob.status) && <p role="status" className="analysisProgress">{currentJob.status==='FAILED'?'Analysis failed. Find the error and Retry in Analysis history.':'Analysis cancelled. Select Run analysis to start again.'}</p>}
            </section>
            <div className="subsectionHead"><h3>Analysis history</h3><span>{videoJobs.data?.total ?? 0} analyses</span></div><JobTable jobs={videoJobs.data?.items ?? []} videos={[selected]} selectedId={selectedJob?.id} loading={videoJobs.isLoading} onOpen={job=>setSelectedJobId(job.id)} onCancel={id=>{void action(()=>api.cancel(id),'Analysis cancelled')}} onRetry={id=>{void action(()=>api.retry(id),'Analysis retried')}}/><Pagination offset={jobOffset} total={videoJobs.data?.total ?? 0} pageSize={20} onChange={setJobOffset} busy={videoJobs.isFetching}/>
            {selectedJob && <>
              <div className="subsectionHead">
                <h3>Analysis results</h3>
                <a className="textButton" href={`/api/v1/analyses/${selectedJob.id}/report`} target="_blank" rel="noreferrer">Export report <ArrowUpRight size={13}/></a>
              </div>
              {selectedJob.model_id==='mock' && <p className="resultsGuide"><strong>Synthetic demo results.</strong> These flags were generated for demonstration.</p>}
              {jobIncidents.isPending ? <Empty text="Loading flagged clips..."/> : jobIncidents.isError ? <p className="resultsGuide" role="alert">The flagged clips could not be loaded.</p> :
                analysisIncidents.length ? <>
                  <p className="resultsGuide">Open a clip to see what Vista flagged, then confirm or reject it.</p>
                  <IncidentTable incidents={analysisIncidents} onSeek={seek} onReview={(id,status)=>setReviewDraft({id,status})} busy={busy}/>
                </> : <Empty text="No clips were flagged" detail="You can still play the full video above."/>}
              <details className="resultDetails">
                <summary>Scores and timeline</summary>
                {predictions.data?.available?<Suspense fallback={<Empty text="Loading scores..."/>}><ScoreChart data={predictions.data.items} threshold={Number(selectedJob.config.threshold ?? .7)}/></Suspense>:<Empty text={predictions.isPending?'Loading scores...':'Score history unavailable'}/>}
                <div className="timelineLabels"><span>00:00</span><span>Click a highlighted interval to seek</span><span>{formatTime(selected.duration)}</span></div>
                <div className="timeline" aria-label="Incident timeline">{analysisIncidents.map(incident=><button key={incident.id} aria-label={`Seek to ${formatTime(incident.start_seconds)}`} title={`${formatTime(incident.start_seconds)} - ${formatTime(incident.end_seconds)}`} style={{left:`${incident.start_seconds/selected.duration*100}%`,width:`${Math.max(.5,(incident.end_seconds-incident.start_seconds)/selected.duration*100)}%`}} onClick={()=>seek(incident)}/>)}</div>
              </details>
            </>}
          </>:<Empty text="Select a video" detail="Choose footage from the library to preview it, run an analysis, and inspect detected sequences." icon={<Film size={25}/>}/>}</section></div>
        </>}

        {page==='incidents'&&<section className="panel"><div className="reviewToolbar"><div className="segmented" aria-label="Filter incident review status">{['ALL','PENDING','CONFIRMED','REJECTED'].map(value=><button key={value} aria-pressed={reviewFilter===value} className={reviewFilter===value?'active':''} onClick={()=>{setReviewFilter(value);setIncidentOffset(0)}}>{value==='ALL'?'All incidents':value==='PENDING'?'Needs review':value==='CONFIRMED'?'Confirmed':'Rejected'}</button>)}</div><span>{incidents.data?.total ?? 0} results</span></div><IncidentTable incidents={visibleIncidents} loading={incidents.isLoading} videos={allVideos} onSeek={seek} onReview={(id,status)=>setReviewDraft({id,status})} busy={busy}/><Pagination offset={incidentOffset} total={incidents.data?.total ?? 0} pageSize={20} onChange={setIncidentOffset} busy={incidents.isFetching}/></section>}
        {reviewDraft&&<ReviewDialog incidentId={reviewDraft.id} initialStatus={reviewDraft.status} onClose={()=>setReviewDraft(null)}/>}
        {page==='compare'&&<Suspense fallback={<Empty text="Loading comparison..."/>}><Comparison/></Suspense>}
        {page==='experiments'&&<Suspense fallback={<Empty text="Loading experiments..."/>}><Experiments/></Suspense>}
        {page==='models'&&<><div className="evaluationNote"><Shield size={15}/><p>Experimental baselines. Scores are uncalibrated, and Hockey Fights results do not establish performance on surveillance footage.</p></div><div className="modelgrid">{models.isLoading?<Empty text="Loading models..."/>:models.isError?<div className="error">Model registry unavailable.</div>:models.data?.items.map(model=><ModelCard key={`${model.id}@${model.version}`} model={model}/>)}</div></>}
        {page==='analytics'&&<Suspense fallback={<Empty text="Loading analytics..."/>}><Analytics/></Suspense>}
        {page==='settings'&&<div className="settingsGrid"><section className="panel"><div className="panelHead"><h2>Runtime</h2></div>{[['API',stats.isError?'Unavailable':'Connected'],['Worker',system.data?.worker_recently_seen?'Online':'No recent heartbeat'],['Mock detector',stats.data?.mock_mode?'Enabled (synthetic)':'Disabled'],['Storage free',system.data?`${(system.data.storage.free_bytes/1024**3).toFixed(1)} GB`:'Unavailable']].map(([label,value])=><div className="settingRow" key={label}><span>{label}</span><strong>{value}</strong></div>)}</section><section className="panel"><div className="panelHead"><h2>Workspace preferences</h2></div><div className="settingRow"><label htmlFor="theme">Appearance</label><select id="theme" value={theme} onChange={e=>setTheme(e.target.value)}><option value="dark">Dark</option><option value="light">Light</option></select></div><div className="settingRow"><span>Access</span><strong>Local environment</strong></div><p className="settingsNote">Videos remain in the configured local storage. All detections require human review.</p></section><section className="panel"><div className="panelHead"><h2>Queue</h2></div>{Object.entries(system.data?.queue ?? {}).length?Object.entries(system.data?.queue ?? {}).map(([state,count])=><div className="settingRow" key={state}><StatusLabel status={state}/><strong>{count}</strong></div>):<Empty text="No jobs in the queue"/>}</section><section className="panel"><div className="panelHead"><h2>Analysis defaults</h2></div>{Object.entries(system.data?.defaults ?? {}).map(([name,value])=><div className="settingRow" key={name}><span>{name.replaceAll('_',' ')}</span><strong>{value}</strong></div>)}</section></div>}
        <footer className="pageFooter"><span>VISTA / Video analysis workspace</span><span>Human verification required</span></footer>
      </main>
    </div>
  </div>
}

function Empty({text,detail,icon}:{text:string;detail?:string;icon?:React.ReactNode}) {
  return <div className="empty">{icon&&<div className="emptyIcon">{icon}</div>}<strong>{text}</strong>{detail&&<p>{detail}</p>}</div>
}

function StatusLabel({status}:{status:string}) {
  const labels:Record<string,string>={COMPLETED:'Completed',PROCESSING:'Processing',PENDING:'Needs review',QUEUED:'Queued',FAILED:'Failed',CANCELLED:'Cancelled',CONFIRMED:'Confirmed',REJECTED:'Rejected',CONNECTED:'Online',UNAVAILABLE:'Unavailable',CHECKING:'Checking'}
  return <span className={`status status-${status.toLowerCase()}`}><span/>{labels[status] ?? status}</span>
}

function JobTable({jobs,videos,onOpen,loading,selectedId,onCancel,onRetry}:{jobs:Job[];videos:Video[];onOpen:(job:Job)=>void;loading?:boolean;selectedId?:string;onCancel?:(id:string)=>void;onRetry?:(id:string)=>void}) {
  if(!jobs.length)return <Empty text={loading?'Loading analyses...':'No analyses yet'} detail={loading?undefined:'Upload footage and run an analysis to see results here.'}/>
  return <div className="tableScroll"><table className="dataTable"><thead><tr><th>Footage</th><th>Detector</th><th>Status</th><th>Actions</th></tr></thead><tbody>{jobs.map(job=><tr key={job.id} className={selectedId===job.id?'selectedTableRow':''}><td><button className="tableLink" onClick={()=>onOpen(job)}>{job.video_filename ?? videos.find(video=>video.id===job.video_id)?.filename ?? `Video ${job.video_id.slice(0,8)}`}</button><small>{job.id.slice(0,8)}{job.error&&` / ${job.error}`}</small>{job.status==='PROCESSING'&&<div className="progress" aria-label={`${Math.round(job.progress*100)} percent complete`}><span style={{width:`${job.progress*100}%`}}/></div>}</td><td><span className="mono">{job.model_id}</span>{job.model_id==='mock'&&<small>Synthetic</small>}</td><td><StatusLabel status={job.status==='PENDING'?'QUEUED':job.status}/></td><td><div className="tableActions">{job.status==='COMPLETED'&&<button className="textButton" onClick={()=>onOpen(job)}>{selectedId===job.id?'Selected':'View results'} <ArrowUpRight size={13}/></button>}{onCancel&&['PENDING','PROCESSING'].includes(job.status)&&<button className="textButton" onClick={()=>onCancel(job.id)}>Cancel</button>}{onRetry&&job.status==='FAILED'&&<button className="textButton" onClick={()=>onRetry(job.id)}>Retry</button>}</div></td></tr>)}</tbody></table></div>
}

function IncidentTable({incidents,videos=[],onSeek,onReview,busy,loading}:{incidents:Incident[];videos?:Video[];onSeek:(incident:Incident)=>void;onReview:(id:string,status:string)=>void;busy:boolean;loading?:boolean}) {
  if(!incidents.length)return <Empty text={loading?'Loading incidents...':'No incidents to display'} detail={loading?undefined:'Detected sequences matching this selection will appear here.'}/>
  return <div className="tableScroll"><table className="dataTable incidentTable"><thead><tr><th>Sequence</th><th>Detector</th><th>Score</th><th>Review</th><th>Actions</th></tr></thead><tbody>{incidents.map(incident=><tr key={incident.id}><td><button className="tableLink" onClick={()=>onSeek(incident)}>{formatTime(incident.start_seconds)} - {formatTime(incident.end_seconds)}</button><small>{incident.video_filename ?? videos.find(video=>video.id===incident.video_id)?.filename ?? `Video ${incident.video_id.slice(0,8)}`}</small></td><td><span className="mono">{incident.model_id}</span>{incident.model_id==='mock'&&<small>Synthetic</small>}</td><td className="scoreCell">{incident.max_score.toFixed(2)}</td><td><StatusLabel status={incident.review_status}/></td><td><div className="tableActions"><button className="textButton" onClick={()=>onSeek(incident)}>Inspect <ArrowUpRight size={13}/></button>{incident.clip_available&&<a className="textButton" href={`/api/v1/incidents/${incident.id}/clip`} target="_blank" rel="noreferrer">Clip</a>}{incident.review_status!=='CONFIRMED'&&<button className="reviewButton" disabled={busy} onClick={()=>onReview(incident.id,'CONFIRMED')}>Confirm</button>}<button className="textButton subtle" onClick={()=>onReview(incident.id,incident.review_status)}>History</button>{incident.review_status!=='REJECTED'&&<button className="textButton subtle" disabled={busy} onClick={()=>onReview(incident.id,'REJECTED')}>Reject</button>}</div></td></tr>)}</tbody></table></div>
}
