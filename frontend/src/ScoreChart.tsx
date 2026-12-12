import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export default function ScoreChart({data,threshold}:{data:{start:number;score:number}[];threshold:number}) {
  return <div className="chart" role="img" aria-label="Violence scores over video time">
    <ResponsiveContainer width="100%" height="100%"><LineChart accessibilityLayer data={data}>
      <CartesianGrid vertical={false} stroke="var(--line)" strokeDasharray="3 5"/>
      <XAxis dataKey="start" stroke="var(--faint)" fontSize={11} unit="s"/>
      <YAxis domain={[0,1]} stroke="var(--faint)" fontSize={11}/>
      <Tooltip contentStyle={{background:'var(--surface)',border:'1px solid var(--line)',borderRadius:10,padding:12,color:'var(--text)',fontSize:11}}/>
      <ReferenceLine y={threshold} stroke="var(--danger)" strokeDasharray="4 4"/>
      <Line name="Model score" type="linear" dataKey="score" stroke="var(--accent)" strokeWidth={2} dot={false} isAnimationActive={false}/>
    </LineChart></ResponsiveContainer>
  </div>
}
