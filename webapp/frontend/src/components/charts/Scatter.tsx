import { scaleLog } from 'd3-scale'
import { useMemo, useState, type MouseEvent } from 'react'
import type { VideoRow } from '../../lib/api'
import { compact, int } from '../../lib/format'
import { useWidth } from '../../lib/hooks'

const X_TICKS = [1e4, 1e5, 1e6, 1e7, 1e8, 1e9]
const Y_TICKS = [10, 1e3, 1e5, 1e7, 1e9]

/** Views against channel subscribers on log scales. Fixed axes, so filtering does not move the scale. */
export default function Scatter({ rows, you }: { rows: VideoRow[]; you: { subscribers: number; views: number } | null }) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const height = width < 500 ? 320 : 440
  const m = { top: 16, right: 20, bottom: 44, left: 64 }
  const x = scaleLog().domain([1e4, 1e9]).range([m.left, width - m.right]).clamp(true)
  const y = scaleLog().domain([10, 1e9]).range([height - m.bottom, m.top]).clamp(true)
  const pts = useMemo(() => rows.filter((r) => r.subscribers).map((r) => ({ r, px: x(r.subscribers!), py: y(Math.max(r.views, 10)) })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [rows, width, height])
  const [hover, setHover] = useState<(typeof pts)[number] | null>(null)

  const onMove = (e: MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const mx = e.clientX - box.left, my = e.clientY - box.top
    let best = null, bd = 18 * 18
    for (const p of pts) {
      const d = (p.px - mx) ** 2 + (p.py - my) ** 2
      if (d < bd) { bd = d; best = p }
    }
    setHover(best)
  }

  const tipLeft = hover ? Math.min(Math.max(hover.px - 130, 4), width - 264) : 0
  const tipAbove = hover ? hover.py > 150 : true

  return (
    <div ref={ref} className="relative w-full">
      <svg width={width} height={height} onMouseMove={onMove} onMouseLeave={() => setHover(null)} role="img"
        aria-label={`Scatter plot of views against channel subscribers for ${int(rows.length)} videos, both on log scales.${you ? ` Your video: ${compact(you.views)} predicted views with ${compact(you.subscribers)} subscribers.` : ''}`}>
        {X_TICKS.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={m.top} y2={height - m.bottom} stroke="#333333" />
            <text x={x(t)} y={height - m.bottom + 20} textAnchor="middle" fontSize={12} fill="#AAAAAA">{compact(t)}</text>
          </g>
        ))}
        {Y_TICKS.map((t) => (
          <g key={t}>
            <line x1={m.left} x2={width - m.right} y1={y(t)} y2={y(t)} stroke="#333333" />
            <text x={m.left - 8} y={y(t)} dy="0.32em" textAnchor="end" fontSize={12} fill="#AAAAAA">{compact(t)}</text>
          </g>
        ))}
        <text x={width - m.right} y={height - 6} textAnchor="end" fontSize={12} fill="#AAAAAA">channel subscribers, log scale</text>
        <text transform={`translate(12 ${(height - m.bottom + m.top) / 2}) rotate(-90)`} textAnchor="middle" fontSize={12} fill="#AAAAAA">views, log scale</text>
        <g>
          {pts.map((p) => <circle key={p.r.id} cx={p.px} cy={p.py} r={3} fill="#AAAAAA" fillOpacity={0.4} />)}
        </g>
        {hover && <circle cx={hover.px} cy={hover.py} r={6} fill="#FFFFFF" stroke="#0F0F0F" strokeWidth={2} />}
        {you && (
          <g style={{ transform: `translate(${x(Math.max(you.subscribers, 1e4))}px, ${y(Math.max(you.views, 10))}px)`, transition: 'transform 350ms ease-out' }}>
            <circle r={8} fill="#FF0033" stroke="#0F0F0F" strokeWidth={2.5} />
            <text x={x(Math.max(you.subscribers, 1e4)) > width * 0.7 ? -14 : 14} y={4} textAnchor={x(Math.max(you.subscribers, 1e4)) > width * 0.7 ? 'end' : 'start'}
              fontSize={13} fontWeight={700} fill="#FFFFFF" stroke="#0F0F0F" strokeWidth={4} paintOrder="stroke">Your video</text>
          </g>
        )}
      </svg>
      {hover && (
        <div className="pointer-events-none absolute z-10 w-[260px] rounded-xl bg-field p-3 text-[15px] shadow-[0_12px_32px_rgba(0,0,0,0.6)]"
          style={{ left: tipLeft, top: tipAbove ? hover.py - 12 : hover.py + 16, transform: tipAbove ? 'translateY(-100%)' : undefined }}>
          <p className="line-clamp-2 font-semibold">{hover.r.title}</p>
          <p className="text-muted">{hover.r.channel} · {hover.r.category}</p>
          <p className="mt-1 tnum">{int(hover.r.views)} views · {compact(hover.r.subscribers!)} subscribers</p>
        </div>
      )}
    </div>
  )
}
