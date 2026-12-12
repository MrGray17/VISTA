import { useQuery } from '@tanstack/react-query'
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { request } from './api'

type Distribution = {name:string;count:number}[]
type Report = {durations:Distribution;scores:Distribution;reviews:Distribution;models:Distribution}

export default function Analytics() {
  const report = useQuery({queryKey:['analytics'],queryFn:()=>request<Report>('/api/v1/analytics'),refetchInterval:5000})
  if(report.isLoading) return <div className="empty" role="status">Loading analytics…</div>
  if(report.isError) return <div className="error" role="alert">Analytics could not be loaded.</div>
  return <><div className="evaluationNote"><p>Aggregate counts include all stored records, including synthetic demonstrations when enabled.</p></div><div className="twoColumns">{([
    ['durations','Incident duration'],['scores','Detection score'],['reviews','Human review outcomes'],['models','Model usage'],
  ] as const).map(([key,title])=><section className="panel" key={key}><div className="panelHead"><h3>{title}</h3></div>{report.data?.[key].length ? <div className="chart" role="img" aria-label={title}><ResponsiveContainer width="100%" height="100%"><BarChart accessibilityLayer data={report.data[key]}><XAxis dataKey="name" stroke="var(--faint)" fontSize={11}/><YAxis allowDecimals={false} stroke="var(--faint)" fontSize={11}/><Tooltip contentStyle={{background:'var(--surface)',border:'1px solid var(--line)',color:'var(--text)',fontSize:11}}/><Bar isAnimationActive={false} dataKey="count" fill="var(--accent)"/></BarChart></ResponsiveContainer></div>:<div className="empty">No records yet.</div>}</section>)}</div></>
}
