export type Video = { id: string; filename: string; duration: number; width: number; height: number; created_at: string }
export type Job = { id: string; video_id: string; video_filename?: string; model_id: string; status: string; progress: number; error: string | null; config: Record<string, number | string> }
export type Incident = { model_id: string; id: string; video_id: string; video_filename?: string; job_id: string; start_seconds: number; end_seconds: number; max_score: number; review_status: string; clip_available: boolean; created_at: string }
export type Alert = { id: string; incident_id: string; model_id?: string; read: boolean; created_at: string }
export type Model = { id: string; version?: string; available: boolean; mode?: string; scenario?: string; error?: string; metrics?: Record<string, unknown> | null; validation_metrics?: Record<string, unknown> | null; hardware?: string; dataset_version?: string; threshold?: number; limitations?: string; validation_candidate?:boolean }
export type Stats = { videos: number; completed: number; active: number; incidents: number; mock_mode: boolean; activity: {date: string; count: number}[] }

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try { const body = await response.json(); message = body.error?.message ?? body.detail ?? message } catch { /* response may not be JSON */ }
    throw new Error(typeof message === 'string' ? message : JSON.stringify(message))
  }
  return response.status === 204 ? undefined as T : response.json() as Promise<T>
}

export type Page<T> = {items:T[];total:number}
function query(values:Record<string,string|number|undefined>) {
  const params = new URLSearchParams()
  for(const [key,value] of Object.entries(values))if(value!==undefined)params.set(key,String(value))
  return params.toString()
}
export const api = {
  video: (id:string) => request<Video>(`/api/v1/videos/${id}`),
  system: () => request<{queue:Record<string,number>;worker_recently_seen:boolean;worker_last_seen_seconds:number|null;storage:{used_bytes:number;free_bytes:number;total_bytes:number};defaults:Record<string,number>}>('/api/v1/system'),
  predictions: (id: string) => request<{available:boolean;items:{start:number;end:number;score:number;latency_ms:number}[]}>(`/api/v1/analyses/${id}/predictions`),
  stats: () => request<Stats>('/api/v1/statistics'),
  videos: (offset=0,search='') => request<Page<Video>>(`/api/v1/videos?${query({offset,search,limit:20})}`),
  jobs: (video_id?:string,offset=0) => request<Page<Job>>(`/api/v1/analyses?${query({video_id,offset,limit:20})}`),
  job: (id:string) => request<Job>(`/api/v1/analyses/${id}`),
  incidents: (offset=0,review_status?:string,job_id?:string) => request<Page<Incident>>(`/api/v1/incidents?${query({offset,review_status,job_id,limit:20})}`),
  incident: (id:string) => request<Incident>(`/api/v1/incidents/${id}`),
  analysisIncidents: async (job_id:string) => {const items:Incident[]=[];let offset=0;while(true){const page=await request<Page<Incident>>(`/api/v1/incidents?${query({job_id,offset,limit:100})}`);items.push(...page.items);offset+=page.items.length;if(!page.items.length||offset>=page.total)return items}},
  alerts: () => request<{items: Alert[]}>('/api/v1/alerts'),
  models: () => request<{items: Model[]}>('/api/v1/models'),
  upload: (file: File) => { const form = new FormData(); form.append('file', file); return request<Video>('/api/v1/videos', { method: 'POST', body: form }) },
  analyze: (video_id: string, model_id = 'mock', model_version?: string, threshold?: number) => request<Job>('/api/v1/analyses', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({video_id, model_id, model_version, threshold}) }),
  review: (id: string, status: string, note='', reviewer='Local operator') => request<Incident>(`/api/v1/incidents/${id}/review`, { method: 'PATCH', headers: {'Content-Type':'application/json'}, body: JSON.stringify({status,note,reviewer}) }),
  read: (id: string) => request<Alert>(`/api/v1/alerts/${id}/read`, {method:'PATCH'}),
  cancel: (id: string) => request<Job>(`/api/v1/analyses/${id}/cancel`, {method:'POST'}),
  retry: (id: string) => request<Job>(`/api/v1/analyses/${id}/retry`, {method:'POST'}),
  remove: (id: string) => request<void>(`/api/v1/videos/${id}`, {method:'DELETE'}),
}
