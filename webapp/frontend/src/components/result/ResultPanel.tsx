import { AlertTriangle, BookmarkPlus, Check, Info, LoaderCircle, RotateCcw, WifiOff } from 'lucide-react'
import { useEffect, useState } from 'react'
import { compact, int, parseDuration, pct, plural, sig3 } from '../../lib/format'
import { useCountUp } from '../../lib/hooks'
import { usePredictor } from '../../state/PredictorContext'
import RangeLine from '../charts/RangeLine'
import VideoCard from './VideoCard'

export function ErrorBox({ onRetry, message }: { onRetry: () => void; message?: string | null }) {
  return (
    <div role="alert" className="flex flex-col gap-3 rounded-xl bg-field p-4 sm:flex-row sm:items-center sm:justify-between">
      <p className="flex items-start gap-2.5 text-fg">
        <WifiOff className="mt-0.5 h-5 w-5 shrink-0 text-muted" aria-hidden="true" />
        <span>{message ?? "We couldn't reach the model. Your details are still here. Try again."}</span>
      </p>
      <button type="button" onClick={onRetry} className="btn-secondary shrink-0 bg-line hover:bg-page">
        <RotateCcw className="h-4 w-4" aria-hidden="true" /> Try again
      </button>
    </div>
  )
}

function BigNumber({ value }: { value: number }) {
  const shown = useCountUp(value)
  return <>{sig3(shown)}</>
}

export default function ResultPanel() {
  const { form, prediction: p, status, retry, errorMessage, stale, save, saved, example, errors, hasPredicted } = usePredictor()
  const [justSaved, setJustSaved] = useState(false)
  useEffect(() => { setJustSaved(false) }, [p])
  const loading = status === 'loading'
  const duration = parseDuration(form.durationText)
  const announce = p && !loading ? `Predicted ${sig3(p.views)} views, likely between ${compact(p.low)} and ${compact(p.high)}. ${pct(p.popularity.probability)} chance of being popular.` : ''
  const isSaved = !!p && saved.some((s) => s.prediction === p)

  return (
    <section aria-labelledby="result-heading" className="rounded-2xl bg-panel p-4 sm:p-6">
      <div className="mb-3 flex items-center justify-between gap-3">
        <h2 id="result-heading" className="text-[15px] font-semibold uppercase tracking-[0.08em] text-muted">Your result</h2>
        <span className="flex h-6 items-center gap-1.5 text-sm text-muted" aria-hidden="true">
          {loading && <><LoaderCircle className="h-4 w-4 animate-spin motion-reduce:animate-none" /> Updating</>}
          {!loading && stale && Object.keys(errors).length > 0 && 'Fix the form to update'}
        </span>
      </div>
      <p className="sr-only" aria-live="polite">{announce}</p>

      <VideoCard
        title={form.title} category={form.category} durationSeconds={duration} subscribers={form.subscribers}
        days={form.days} views={p ? p.views : null} loading={loading || stale}
      />

      <div className="mt-5 border-t border-line pt-5">
        {!p && status === 'error' && <ErrorBox onRetry={retry} message={errorMessage} />}

        {!p && status !== 'error' && (
          loading ? (
            <div aria-hidden="true">
              <div className="h-[72px] w-3/4 animate-pulse rounded-lg bg-field motion-reduce:animate-none md:h-[88px]" />
              <div className="mt-4 h-5 w-1/2 animate-pulse rounded bg-field motion-reduce:animate-none" />
              <div className="mt-6 h-10 w-full animate-pulse rounded bg-field motion-reduce:animate-none" />
            </div>
          ) : (
            <div className="py-6">
              <p className="text-2xl font-semibold text-fg">
                {form.title.trim() ? 'Ready when you are.' : 'Add a title to see your prediction.'}
              </p>
              <p className="mt-2 text-muted">
                {form.title.trim()
                  ? 'Press “Predict views” and the predicted views will appear on the card.'
                  : 'The card above fills in as you type. Or use “Try an example” to see a finished prediction.'}
              </p>
            </div>
          )
        )}

        {p && (
          <div className={`transition-opacity duration-200 ${loading || stale ? 'opacity-70' : ''}`}>
            {status === 'error' && <div className="mb-5"><ErrorBox onRetry={retry} message={errorMessage} /></div>}
            <p className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
              <span className="text-[64px] font-semibold leading-[0.95] tracking-[-0.03em] tnum xs:text-[72px] md:text-[88px] lg:text-[80px] xl:text-[92px]" style={{ fontStretch: '90%' }}>
                <BigNumber value={p.views} />
              </span>
              <span className="text-xl font-medium text-muted md:text-2xl">predicted views</span>
            </p>
            <p className="mt-3 text-lg text-fg">
              Likely between <strong className="font-semibold tnum">{compact(p.low)}</strong> and{' '}
              <strong className="font-semibold tnum">{compact(p.high)}</strong>
            </p>
            <div className="mt-2"><RangeLine low={p.low} high={p.high} value={p.views} /></div>
            <p className="mt-1 text-sm text-muted">
              The range is the model's typical error on channels it has never seen: about {p.range_factor.toFixed(1)}× either way.
            </p>

            <dl className="mt-4 grid gap-4 sm:grid-cols-2">
              <div>
                <dt className="text-sm text-muted">Views per day</dt>
                <dd className="text-[28px] font-semibold tnum">{compact(p.views_per_day)} <span className="text-lg font-medium text-muted">per day</span></dd>
                <dd className="text-sm text-muted">over {plural(p.days_after_upload, 'day')} after upload</dd>
              </div>
              <div>
                <dt className="text-sm text-muted">Popularity</dt>
                <dd className="text-[28px] font-semibold tnum">{pct(p.popularity.probability)} <span className="text-lg font-medium text-muted">chance of being popular</span></dd>
                <dd className="text-sm text-muted">
                  The model says popular at {pct(p.popularity.threshold)} or higher
                  {p.popularity.is_popular ? ', so it calls this video popular.' : '.'}
                </dd>
              </div>
            </dl>

            {p.warnings.length > 0 && (
              <ul className="mt-4 space-y-2">
                {p.warnings.map((w) => (
                  <li key={w.text} className="flex items-start gap-2.5 rounded-xl bg-field px-3.5 py-3 text-[15px]">
                    <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-muted" aria-hidden="true" />{w.text}
                  </li>
                ))}
              </ul>
            )}

            {example?.actual && !stale && (
              <p className="mt-4 flex items-start gap-2.5 rounded-xl bg-field px-3.5 py-2.5 text-[15px]">
                <Info className="mt-0.5 h-5 w-5 shrink-0 text-muted" aria-hidden="true" />
                <span>
                  Real result: this {example.actual.channel} video had <strong className="tnum">{int(example.actual.views)}</strong> views
                  after {plural(example.actual.days_after_upload, 'day')}. The models never saw this channel during training.
                </span>
              </p>
            )}

            <div className="mt-5 flex flex-wrap items-center gap-3">
              <button type="button" className="btn-secondary" onClick={() => { save(); setJustSaved(true) }}
                disabled={!hasPredicted || stale || loading || isSaved}>
                {isSaved ? <Check className="h-5 w-5" aria-hidden="true" /> : <BookmarkPlus className="h-5 w-5" aria-hidden="true" />}
                {isSaved ? 'Saved' : 'Save this version'}
              </button>
              <span className="text-sm text-muted" aria-live="polite">
                {justSaved && isSaved ? (
                  <>Saved. <a href="#compare" className="font-semibold text-fg underline underline-offset-4">Compare versions</a></>
                ) : saved.length >= 3 && !isSaved ? 'Saving replaces the oldest of your 3 versions.' : `${saved.length} of 3 versions saved`}
              </span>
            </div>
          </div>
        )}
      </div>
    </section>
  )
}
