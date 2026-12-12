import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export default function ActivityChart({data}:{data:{date:string;count:number}[]}) {
  return <div className="chart" role="img" aria-label="Daily incident counts for the last seven days">
    <ResponsiveContainer width="100%" height="100%"><BarChart accessibilityLayer data={data} barSize={24} margin={{top:8,right:12,bottom:6,left:0}}>
      <CartesianGrid vertical={false} stroke="var(--line)" strokeDasharray="3 5"/>
      <XAxis dataKey="date" stroke="var(--faint)" tickLine={false} axisLine={false} fontSize={11}/>
      <YAxis allowDecimals={false} stroke="var(--faint)" tickLine={false} axisLine={false} fontSize={11}/>
      <Tooltip cursor={{fill:'var(--accent-soft)'}} contentStyle={{background:'var(--surface)',border:'1px solid var(--line)',borderRadius:10,padding:12,color:'var(--text)',fontSize:11}}/>
      <Bar isAnimationActive={false} name="Incidents" dataKey="count" fill="var(--accent)" radius={[5,5,0,0]}/>
    </BarChart></ResponsiveContainer>
  </div>
}
