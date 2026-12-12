import { useRef, useState } from 'react'
import { ArrowUpRight, FileVideo, UploadCloud, LoaderCircle } from 'lucide-react'

export default function UploadZone({onUpload,busy}:{onUpload:(file:File)=>void;busy:boolean}) {
  const input = useRef<HTMLInputElement>(null)
  const [dragging,setDragging] = useState(false)
  return <section aria-label="Upload video" className={`uploadZone ${dragging?'dragging':''} ${busy?'uploadBusy':''}`}
    onDragOver={event=>{event.preventDefault();if(!busy)setDragging(true)}}
    onDragLeave={()=>setDragging(false)}
    onDrop={event=>{event.preventDefault();setDragging(false);const file=event.dataTransfer.files[0];if(file&&!busy)onUpload(file)}}>
    <div className="uploadSymbol">{busy?<LoaderCircle className="spin" size={25}/>:<UploadCloud size={25}/>}</div>
    <div className="uploadCopy"><h3>{busy?'Preparing video...':'Upload footage'}</h3><p>{busy?'Uploading and preparing browser playback.':'Drop a video here, or browse your files.'}</p><small><FileVideo size={13}/> MP4, AVI, MOV, MKV or WebM</small></div>
    <button className="secondary" disabled={busy} onClick={()=>input.current?.click()}>Browse files <ArrowUpRight size={16}/></button>
    <input ref={input} type="file" hidden accept=".mp4,.avi,.mov,.mkv,.webm" aria-label="Choose video file" disabled={busy} onChange={event=>{const file=event.target.files?.[0];if(file)onUpload(file);event.target.value=''}}/>
  </section>
}
