import { Menu, MenuButton, MenuItem, MenuItems } from '@headlessui/react'
import { ChevronDown, Sparkles } from 'lucide-react'
import { useEffect, useRef, type FormEvent } from 'react'
import {
  CategoryField, DescriptionField, DurationField, Segments, SubscribersField, TagsField, TitleField,
} from '../components/form/Fields'
import Histogram from '../components/charts/Histogram'
import CompareVersions from '../components/result/CompareVersions'
import Factors from '../components/result/Factors'
import ResultPanel, { ErrorBox } from '../components/result/ResultPanel'
import { compact, impliedMonth, int, MONTHS, pct, sig3, WEEKDAYS } from '../lib/format'
import { useInView } from '../lib/hooks'
import { TITLE_MAX, usePredictor, type FieldName } from '../state/PredictorContext'
import { useResults } from '../state/ResultsContext'

const DAY_PRESETS = [7, 30, 90, 365]
const FIELD_ORDER: FieldName[] = ['title', 'category', 'duration', 'subscribers', 'days', 'description']

function ExampleMenu() {
  const { data } = useResults()
  const { loadExample } = usePredictor()
  return (
    <Menu>
      <MenuButton className="btn-ghost -mr-2 shrink-0 text-fg" disabled={!data}>
        <Sparkles className="h-4 w-4" aria-hidden="true" /> Try an example
        <ChevronDown className="h-4 w-4" aria-hidden="true" />
      </MenuButton>
      <MenuItems anchor="bottom end" className="z-40 mt-2 w-[min(22rem,calc(100vw-2rem))] rounded-xl bg-field p-1.5 shadow-[0_12px_32px_rgba(0,0,0,0.6)] focus:outline-none">
        {data?.examples.map((ex) => (
          <MenuItem key={ex.id}>
            <button type="button" onClick={() => loadExample(ex)} className="block w-full rounded-lg px-3 py-2.5 text-left data-focus:bg-line">
              <span className="line-clamp-2 font-semibold text-fg">{ex.title}</span>
              <span className="block text-sm text-muted">{ex.category} · {ex.source}</span>
            </button>
          </MenuItem>
        ))}
      </MenuItems>
    </Menu>
  )
}

function VideoForm() {
  const { data } = useResults()
  const { form, update, errors, showErrors, submit, status, hasPredicted } = usePredictor()
  const formRef = useRef<HTMLFormElement>(null)
  const err = (f: FieldName) => (showErrors ? errors[f] : undefined)
  const month = Number.isFinite(form.days) && form.days > 0 ? MONTHS[impliedMonth(form.days) - 1] : "the month of upload"
  const custom = !DAY_PRESETS.includes(form.days)

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!submit()) {
      // focus the first field with a problem
      const first = FIELD_ORDER.find((f) => errors[f])
      const el = formRef.current?.querySelector<HTMLElement>(`[data-field="${first}"] input, [data-field="${first}"] textarea`)
      el?.focus()
    } else if (window.matchMedia('(max-width: 1023px)').matches) {
      document.getElementById('result')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }

  return (
    <form ref={formRef} onSubmit={onSubmit} noValidate aria-labelledby="form-heading" className="space-y-7">
      <div className="flex items-center justify-between gap-3">
        <h2 id="form-heading" className="text-[15px] font-semibold uppercase tracking-[0.08em] text-muted">Your video</h2>
        <ExampleMenu />
      </div>
      <div data-field="title"><TitleField value={form.title} onChange={(title) => update({ title })} error={form.title.length > TITLE_MAX ? errors.title : err('title')} max={TITLE_MAX} /></div>
      <div data-field="category">
        <CategoryField value={form.category} onChange={(category) => update({ category })} options={data?.model.categories ?? []}
          rare={data?.model.rare_categories ?? []} error={err('category')} />
      </div>
      <div data-field="duration"><DurationField value={form.durationText} onChange={(durationText) => update({ durationText })} error={errors.duration} /></div>
      <div data-field="subscribers">
        <SubscribersField value={form.subscribers} text={form.subscribersText}
          onChange={(subscribers, subscribersText) => update({ subscribers, subscribersText })} error={errors.subscribers} />
      </div>
      <Segments legend="Upload day" value={form.weekday} onChange={(weekday) => update({ weekday })}
        options={WEEKDAYS.map((d, i) => ({ value: i, label: d.slice(0, 3), long: d }))} />
      <div data-field="days">
        <Segments
          legend="Days after upload" value={custom ? -1 : form.days}
          onChange={(v) => update({ days: v === -1 ? (custom ? form.days : 14) : v })}
          options={[...DAY_PRESETS.map((d) => ({ value: d, label: `${d} days` })), { value: -1, label: 'Other' }]}
          hint={<>How long after upload the views are counted. The model also uses the upload month, here {month}, counted back from today.</>}
        >
          {custom && (
            <label className="flex items-center gap-2">
              <span className="sr-only">Number of days after upload</span>
              <input type="number" min={1} max={7300} value={Number.isFinite(form.days) ? form.days : ''}
                onChange={(e) => update({ days: e.target.value === '' ? NaN : Math.round(Number(e.target.value)) })}
                className="field h-10 w-24 py-1.5 tnum" aria-invalid={!!errors.days} />
              <span className="text-muted">days</span>
            </label>
          )}
        </Segments>
        {errors.days && <p className="mt-1.5 text-[15px] font-medium">{errors.days}</p>}
      </div>
      <TagsField tags={form.tags} onChange={(tags) => update({ tags })} />
      <div data-field="description">
        <DescriptionField value={form.description} title={form.title} onChange={(description) => update({ description })} error={err('description')} />
      </div>
      <div className="flex flex-wrap items-center gap-4 pt-1">
        <button type="submit" className="btn-primary w-full sm:w-auto" disabled={status === 'loading' && !hasPredicted}>
          Predict views
        </button>
        {hasPredicted && <p className="text-[15px] text-muted">The result now updates as you type.</p>}
      </div>
    </form>
  )
}

function MobileBar({ visible }: { visible: boolean }) {
  const { prediction: p } = usePredictor()
  if (!p) return null
  return (
    <div className={`fixed inset-x-0 bottom-0 z-30 bg-panel/95 px-4 py-3 shadow-[0_-8px_24px_rgba(0,0,0,0.5)] transition-transform duration-300 lg:hidden ${visible ? 'translate-y-0' : 'translate-y-full'}`}
      aria-hidden={!visible}>
      <div className="mx-auto flex max-w-[768px] items-center justify-between gap-3">
        <p className="min-w-0 leading-tight">
          <span className="block text-2xl font-semibold tnum">{sig3(p.views)}</span>
          <span className="text-sm text-muted">predicted views · {pct(p.popularity.probability)} popular</span>
        </p>
        <a href="#result" tabIndex={visible ? 0 : -1} className="btn-secondary min-h-10 shrink-0 bg-line px-4 text-[15px]">See result</a>
      </div>
    </div>
  )
}

export default function TestVideo() {
  const { data, error, reload } = useResults()
  const { prediction: p, setCategories } = usePredictor()
  const [resultRef, resultInView] = useInView<HTMLDivElement>()
  useEffect(() => { if (data) setCategories(data.model.categories) }, [data, setCategories])
  const hist = data?.model.views_per_day_histogram

  return (
    <div className="mx-auto max-w-[1280px] px-4 md:px-6 lg:px-8">
      <header className="pb-8 pt-8 md:pt-12">
        <h1 className="text-[34px] font-semibold leading-tight tracking-tight md:text-5xl">Will your video take off?</h1>
        <p className="mt-2 text-lg text-muted md:text-xl">Enter the details and see what the models expect.</p>
      </header>

      {error && <div className="mb-6"><ErrorBox onRetry={reload} /></div>}

      <div className="grid gap-10 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] lg:gap-12">
        <VideoForm />
        <div id="result" ref={resultRef} className="scroll-mt-24 lg:sticky lg:top-[80px] lg:self-start">
          <ResultPanel />
        </div>
      </div>

      <section aria-labelledby="lands-heading" className="mt-20">
        <h2 id="lands-heading" className="h-section">Where your video lands among {data ? int(data.dataset.videos) : '…'} real videos</h2>
        <p className="mt-2 max-w-3xl text-lg text-muted">
          {p
            ? <>Your predicted <strong className="text-fg">{compact(p.views_per_day)} views per day</strong> is more than {pct(p.share_below_per_day)} of the videos we collected. Videos at {int(p.popularity.cutoff_views_per_day)} views per day or more are “popular”: the top 20% of the training videos.</>
            : <>Views per day of every video we collected. Your video appears as a red line after your first prediction.</>}
        </p>
        <div className="mt-6 rounded-2xl bg-panel p-4 md:p-6">
          {hist ? (
            <Histogram edges={hist.log10_edges} counts={hist.counts} cutoff={data!.model.popular_threshold_views_per_day}
              marker={p ? p.views_per_day : null} />
          ) : (
            <div className="h-[280px] animate-pulse rounded-lg bg-field motion-reduce:animate-none" aria-label="Loading chart" />
          )}
        </div>
      </section>

      <section aria-labelledby="factors-heading" className="mt-20">
        <h2 id="factors-heading" className="h-section">What helped and what held it back</h2>
        {p ? (
          <div className="mt-6 max-w-4xl"><Factors prediction={p} /></div>
        ) : (
          <p className="mt-2 text-lg text-muted">After your first prediction, the factors that raised or lowered it appear here in plain words.</p>
        )}
      </section>

      <section id="compare" aria-labelledby="compare-heading" className="mt-20 scroll-mt-24">
        <h2 id="compare-heading" className="h-section">Compare versions</h2>
        <p className="mb-6 mt-2 text-lg text-muted">These are patterns in the data, not guaranteed causes.</p>
        <CompareVersions />
      </section>

      <MobileBar visible={!!p && !resultInView} />
    </div>
  )
}
