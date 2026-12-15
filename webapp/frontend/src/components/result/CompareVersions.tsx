import { RotateCcw, Trash2 } from 'lucide-react'
import { compact, formatDuration, parseDuration, pct, plural, sig3, WEEKDAYS } from '../../lib/format'
import { usePredictor, type SavedVersion } from '../../state/PredictorContext'

const ROWS: { label: string; get: (v: SavedVersion) => string }[] = [
  { label: 'Category', get: (v) => v.form.category },
  { label: 'Duration', get: (v) => formatDuration(parseDuration(v.form.durationText) ?? 0) },
  { label: 'Subscribers', get: (v) => compact(v.form.subscribers) },
  { label: 'Upload day', get: (v) => WEEKDAYS[v.form.weekday] },
  { label: 'Days after upload', get: (v) => String(v.form.days) },
  { label: 'Tags', get: (v) => String(v.form.tags.length) },
  { label: 'Description', get: (v) => plural(v.form.description.length, 'character') },
]

export default function CompareVersions() {
  const { saved, removeSaved, restore } = usePredictor()
  if (saved.length === 0) {
    return (
      <p className="max-w-2xl text-muted">
        Press “Save this version” under your result, change something, for example the title, and save again.
        Up to 3 versions appear here side by side.
      </p>
    )
  }
  const best = Math.max(...saved.map((s) => s.prediction.views))
  const uniqueBest = saved.filter((s) => sig3(s.prediction.views) === sig3(best)).length === 1
  const differs = (get: (v: SavedVersion) => string) => new Set(saved.map(get)).size > 1
  return (
    <div>
      <ol className="grid gap-4 md:grid-cols-3">
        {saved.map((v, i) => (
          <li key={v.id} className="flex flex-col rounded-2xl bg-panel p-5">
            <div className="flex items-center justify-between text-sm text-muted">
              <span>Version {i + 1}</span>
              {saved.length > 1 && uniqueBest && v.prediction.views === best && <span className="rounded-full bg-fg px-2 py-0.5 font-semibold text-page">Most views</span>}
            </div>
            <h3 className={`mt-2 line-clamp-2 text-lg font-semibold leading-snug ${differs((s) => s.form.title) ? 'text-fg' : 'text-muted'}`}>
              {v.form.title}
            </h3>
            <p className="mt-3 text-[40px] font-semibold leading-none tracking-tight tnum">{sig3(v.prediction.views)}</p>
            <p className="text-muted">predicted views</p>
            <dl className="mt-4 space-y-1.5 text-[15px]">
              <div className="flex justify-between gap-3"><dt className="text-muted">Likely range</dt><dd className="tnum">{compact(v.prediction.low)} to {compact(v.prediction.high)}</dd></div>
              <div className="flex justify-between gap-3"><dt className="text-muted">Per day</dt><dd className="tnum">{compact(v.prediction.views_per_day)}</dd></div>
              <div className="flex justify-between gap-3"><dt className="text-muted">Chance of popular</dt><dd className="tnum">{pct(v.prediction.popularity.probability)}</dd></div>
            </dl>
            <dl className="mt-4 space-y-1.5 border-t border-line pt-4 text-[15px]">
              {ROWS.map((r) => {
                const d = differs(r.get)
                return (
                  <div key={r.label} className="flex justify-between gap-3">
                    <dt className="text-muted">{r.label}</dt>
                    <dd className={`text-right tnum ${d ? 'font-semibold text-fg' : 'text-muted'}`}>{r.get(v)}</dd>
                  </div>
                )
              })}
            </dl>
            <div className="mt-auto flex gap-2 pt-5">
              <button type="button" className="btn-secondary min-h-10 flex-1 px-3 text-[15px]" onClick={() => { restore(v); window.scrollTo({ top: 0 }) }}>
                <RotateCcw className="h-4 w-4" aria-hidden="true" /> Load into form
              </button>
              <button type="button" className="btn-secondary min-h-10 px-3" onClick={() => removeSaved(v.id)} aria-label={`Remove version ${i + 1}`}>
                <Trash2 className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </li>
        ))}
      </ol>
      {saved.length > 1 && <p className="mt-4 text-[15px] text-muted">Bold values differ between versions.</p>}
    </div>
  )
}
