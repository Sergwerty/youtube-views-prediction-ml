import { scaleLog } from 'd3-scale'
import { compact } from '../../lib/format'

const TICKS = [100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9]

/** Likely range on a log line from 10 to 1B views, with the prediction marked. */
export default function RangeLine({ low, high, value }: { low: number; high: number; value: number }) {
  const x = scaleLog().domain([10, 1e10]).range([0, 100]).clamp(true)
  const l = x(Math.max(low, 10)), h = x(Math.max(high, 10)), v = x(Math.max(value, 10))
  return (
    <figure className="w-full" aria-label={`Likely range from ${compact(low)} to ${compact(high)} views, prediction ${compact(value)}`}>
      <div className="relative h-10" aria-hidden="true">
        <div className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 bg-line" />
        {TICKS.map((t) => (
          <div key={t} className="absolute top-1/2 h-2 w-px -translate-y-1/2 bg-line" style={{ left: `${x(t)}%` }} />
        ))}
        <div className="absolute top-1/2 h-2.5 -translate-y-1/2 rounded-full bg-muted/70 transition-[left,width] duration-300 ease-out"
          style={{ left: `${l}%`, width: `${h - l}%` }} />
        <div className="absolute top-1/2 h-0 w-0 transition-[left] duration-300 ease-out" style={{ left: `${v}%` }}>
          <span className="absolute -left-[9px] -top-[9px] h-[18px] w-[18px] rounded-full border-[3px] border-page bg-accent" />
        </div>
      </div>
      <div className="relative h-5 text-xs text-muted tnum" aria-hidden="true">
        {TICKS.map((t, i) => (
          <span key={t} className={`absolute -translate-x-1/2 ${i % 2 ? 'hidden sm:inline' : ''}`} style={{ left: `${x(t)}%` }}>{compact(t)}</span>
        ))}
      </div>
    </figure>
  )
}
