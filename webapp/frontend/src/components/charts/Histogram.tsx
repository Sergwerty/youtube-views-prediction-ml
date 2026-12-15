import { scaleLinear } from 'd3-scale'
import { compact, int } from '../../lib/format'
import { useWidth } from '../../lib/hooks'

interface Props {
  edges: number[]            // log10 bin edges
  counts: number[]
  cutoff: number             // popular cutoff, views per day
  marker: number | null      // the visitor's predicted views per day
}

const TICK_LABELS = ['1', '10', '100', '1K', '10K', '100K', '1M', '10M', '100M']

/** Views per day of every video on a log scale, with the popular cutoff and the visitor's video. */
export default function Histogram({ edges, counts, cutoff, marker }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const narrow = width < 560
  const height = narrow ? 220 : 280
  const m = { top: narrow ? 16 : 60, right: 24, bottom: 52, left: 44 }
  const lo = edges[0], hi = edges[edges.length - 1]
  const x = scaleLinear().domain([lo, hi]).range([m.left, width - m.right])
  const y = scaleLinear().domain([0, Math.max(...counts)]).nice().range([height - m.bottom, m.top])
  const xc = x(Math.log10(cutoff))
  const xm = marker !== null ? x(Math.min(hi, Math.max(lo, Math.log10(Math.max(marker, 1))))) : null
  const anchor = (px: number) => (px > width * 0.6 ? 'end' : 'start')
  const dx = (px: number) => (px > width * 0.6 ? -8 : 8)
  const ticks = Array.from({ length: Math.floor(hi) - Math.ceil(lo) + 1 }, (_, i) => Math.ceil(lo) + i).filter((t) => !narrow || t % 2 === 0)
  const yTicks = y.ticks(4)
  const markerLabel = marker !== null ? `Your video: ${compact(marker)} per day` : ''
  const cutoffLabel = `Popular: ${int(cutoff)}+ per day`

  return (
    <div ref={ref} className="w-full">
      {narrow && (
        <ul className="mb-3 space-y-1 text-[15px]" aria-hidden="true">
          {marker !== null && <li className="flex items-center gap-2 font-semibold"><span className="h-4 w-[3px] rounded bg-accent" />{markerLabel}</li>}
          <li className="flex items-center gap-2"><span className="h-4 w-0 border-l-2 border-dashed border-fg" />{cutoffLabel}</li>
        </ul>
      )}
      <svg width={width} height={height} role="img" className="overflow-visible"
        aria-label={`Histogram of views per day for ${int(counts.reduce((a, b) => a + b, 0))} videos on a log scale. Popular cutoff at ${int(cutoff)} views per day.${marker !== null ? ` Your video: ${compact(marker)} views per day.` : ''}`}>
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={m.left} x2={width - m.right} y1={y(t)} y2={y(t)} stroke="#333333" />
            <text x={m.left - 8} y={y(t)} dy="0.32em" textAnchor="end" fontSize={12} fill="#AAAAAA" className="tnum">{t}</text>
          </g>
        ))}
        {counts.map((c, i) => (
          <rect key={i} x={x(edges[i]) + 1} width={Math.max(1, x(edges[i + 1]) - x(edges[i]) - 2)}
            y={y(c)} height={y(0) - y(c)} rx={2} fill="#AAAAAA" fillOpacity={edges[i] >= Math.log10(cutoff) - 1e-9 ? 0.85 : 0.5} />
        ))}
        {ticks.map((t) => (
          <text key={t} x={x(t)} y={height - m.bottom + 20} textAnchor="middle" fontSize={12} fill="#AAAAAA" className="tnum">
            {TICK_LABELS[t] ?? `1e${t}`}
          </text>
        ))}
        <text x={(m.left + width - m.right) / 2} y={height - 6} textAnchor="middle" fontSize={12} fill="#AAAAAA">views per day, log scale</text>
        <text x={4} y={m.top - (narrow ? 4 : 8)} fontSize={12} fill="#AAAAAA" dy={narrow ? '-0.2em' : 0}>{narrow ? '' : 'videos'}</text>

        {/* popular cutoff */}
        <line x1={xc} x2={xc} y1={narrow ? m.top : m.top - 20} y2={height - m.bottom} stroke="#FFFFFF" strokeWidth={1.5} strokeDasharray="4 4" />
        {!narrow && (
          <text x={xc + dx(xc)} y={m.top - 8} textAnchor={anchor(xc)} fontSize={13} fill="#FFFFFF" fontWeight={600}>{cutoffLabel}</text>
        )}

        {/* the visitor's video */}
        {xm !== null && marker !== null && (
          <g style={{ transform: `translateX(${xm}px)`, transition: 'transform 350ms cubic-bezier(.2,.7,.2,1)' }}>
            <line x1={0} x2={0} y1={narrow ? m.top : m.top - 46} y2={height - m.bottom} stroke="#FF0033" strokeWidth={3} />
            <circle cx={0} cy={height - m.bottom} r={6} fill="#FF0033" stroke="#0F0F0F" strokeWidth={2} />
            {!narrow && (
              <text x={dx(xm)} y={m.top - 36} textAnchor={anchor(xm)} fontSize={13} fill="#FFFFFF" fontWeight={700}>{markerLabel}</text>
            )}
          </g>
        )}
      </svg>
    </div>
  )
}
