import { useEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { X } from 'lucide-react'
import { api, request } from './api'

type Event={id:string;status:string;previous_status:string;reviewer:string;note:string;created_at:string}
export default function ReviewDialog({incidentId,initialStatus,onClose}:{incidentId:string;initialStatus:string;onClose:()=>void}) {
  const dialog=useRef<HTMLDialogElement>(null)
  const client=useQueryClient()
  const [status,setStatus]=useState(initialStatus)
  const [reviewer,setReviewer]=useState('Local operator')
  const [note,setNote]=useState('')
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const history=useQuery({queryKey:['reviews',incidentId],queryFn:()=>request<{items:Event[]}>(`/api/v1/incidents/${incidentId}/reviews`)})
  const incident=useQuery({queryKey:['incident',incidentId],queryFn:()=>api.incident(incidentId)})
  useEffect(()=>{dialog.current?.showModal()},[])
  return <dialog ref={dialog} className="reviewDialog" aria-labelledby="review-dialog-title" onCancel={onClose} onClose={onClose}><div className="dialogHead"><h2 id="review-dialog-title">Incident review</h2><button className="iconButton" aria-label="Close review" onClick={onClose}><X size={18}/></button></div>
    {incident.data?.model_id==='mock' && <p className="reviewSynthetic">Synthetic demonstration</p>}
    {incident.data?.clip_available && <video className="reviewPlayer" aria-label="Flagged clip" controls playsInline preload="metadata" src={`/api/v1/incidents/${incidentId}/clip`}/>}
    <p className="dialogNote">{incident.data?.clip_available ? 'Watch the clip, then confirm or reject the alert.' : incident.isError ? 'The flagged clip could not be loaded.' : 'Choose a decision based on the footage you reviewed.'} Saved decisions include your reviewer name and the time.</p>
    <form onSubmit={async event=>{event.preventDefault();setBusy(true);setError('');try{await api.review(incidentId,status,note,reviewer);await client.invalidateQueries();onClose()}catch(e){setError(e instanceof Error?e.message:'Review failed')}finally{setBusy(false)}}}><label>Decision<select aria-label="Decision" value={status} onChange={e=>setStatus(e.target.value)}><option value="PENDING">Needs review</option><option value="CONFIRMED">Confirmed</option><option value="REJECTED">Rejected</option></select></label><label>Reviewer<input required maxLength={100} value={reviewer} onChange={e=>setReviewer(e.target.value)}/></label><label>Review note<textarea maxLength={2000} rows={3} value={note} onChange={e=>setNote(e.target.value)} placeholder="What evidence supports this decision?"/></label>{error&&<p className="error" role="alert">{error}</p>}<div className="dialogActions"><button type="button" className="secondary" onClick={onClose}>Cancel</button><button className="primary" disabled={busy}>{busy?'Saving...':'Save review'}</button></div></form><div className="reviewHistory"><h3>Decision history</h3>{history.isError?<p role="alert">History could not be loaded.</p>:history.data?.items.length?history.data.items.map(event=><article key={event.id}><strong>{event.previous_status} → {event.status}</strong><small>{event.reviewer} / {new Date(event.created_at).toLocaleString()}</small>{event.note&&<p>{event.note}</p>}</article>):<p>{history.isLoading?'Loading history...':'No decisions recorded yet.'}</p>}</div></dialog>
}
