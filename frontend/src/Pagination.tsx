import { ChevronLeft, ChevronRight } from 'lucide-react'

export default function Pagination({offset,total,pageSize,onChange,busy=false}:{offset:number;total:number;pageSize:number;onChange:(offset:number)=>void;busy?:boolean}) {
  if(total <= pageSize && offset===0)return null
  return <nav className="pagination" aria-label="Pagination">
    <span aria-live="polite">{total===0?'No results':`${Math.min(offset+1,total)}-${Math.min(offset+pageSize,total)} of ${total}`}</span>
    <div><button className="secondary" aria-label="Previous page" disabled={busy||offset===0} onClick={()=>onChange(Math.max(0,offset-pageSize))}><ChevronLeft size={15}/></button><button className="secondary" aria-label="Next page" disabled={busy||offset+pageSize>=total} onClick={()=>onChange(offset+pageSize)}><ChevronRight size={15}/></button></div>
  </nav>
}
