import { useState } from 'react'
import { ArrowUpRight, Film } from 'lucide-react'
import type { Video } from './api'
import VistaMark from './VistaMark'

function FootagePreview({ video, index, onOpen }: { video: Video; index: number; onOpen: (video: Video) => void }) {
  const [ready, setReady] = useState(false)
  const [failed, setFailed] = useState(false)
  const duration = `${Math.floor(video.duration / 60).toString().padStart(2, '0')}:${Math.floor(video.duration % 60).toString().padStart(2, '0')}`

  return <button className="footageCard" onClick={() => onOpen(video)} aria-label={`Open ${video.filename}`}>
    <div className={`footagePreview ${ready ? 'previewReady' : ''}`}>
      <div className="previewPlaceholder"><VistaMark/>{failed && <span>Preview unavailable</span>}</div>
      {!failed && <video
        src={`/api/v1/videos/${video.id}/content`}
        muted playsInline preload="metadata" aria-hidden="true" tabIndex={-1}
        onLoadedMetadata={event => {
          const media = event.currentTarget
          if (Number.isFinite(media.duration) && media.duration > 0) media.currentTime = Math.min(.15, media.duration / 2)
        }}
        onSeeked={() => setReady(true)}
        onLoadedData={() => setReady(true)}
        onError={() => { setFailed(true); setReady(false) }}
      />}
      <span className="footageIndex">{String(index + 1).padStart(2, '0')} / FOOTAGE</span>
      <span className="footageDuration">{duration}</span>
      <span className="footageOpen"><ArrowUpRight size={18}/></span>
    </div>
    <div className="footageCaption"><span className="footageFileIcon"><Film size={16}/></span><span><strong>{video.filename}</strong><small>{video.width} × {video.height} · Recorded video</small></span><ArrowUpRight size={15}/></div>
  </button>
}

export default function FootageShelf({ videos, onOpen, onBrowse }: { videos: Video[]; onOpen: (video: Video) => void; onBrowse: () => void }) {
  if (!videos.length) return null
  return <section className="footageShelf" aria-labelledby="recent-footage-title">
    <div className="shelfHeading"><h2 id="recent-footage-title">Recent footage<span> / {Math.min(videos.length, 3).toString().padStart(2, '0')}</span></h2><button className="textButton" onClick={onBrowse}>View library <ArrowUpRight size={14}/></button></div>
    <div className="footageGrid">{videos.slice(0, 3).map((video, index) => <FootagePreview key={video.id} video={video} index={index} onOpen={onOpen}/>)}</div>
  </section>
}
