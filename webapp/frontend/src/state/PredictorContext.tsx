import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { api, ApiError, type Example, type Prediction, type PredictRequest } from '../lib/api'
import { formatDuration, impliedMonth, parseCount, parseDuration } from '../lib/format'

export interface FormState {
  title: string
  category: string
  durationText: string
  subscribers: number
  subscribersText: string
  weekday: number
  days: number
  tags: string[]
  description: string
}

export type FieldName = 'title' | 'category' | 'duration' | 'subscribers' | 'days' | 'description'
export type Errors = Partial<Record<FieldName, string>>

export interface SavedVersion {
  id: string
  savedAt: number
  form: FormState
  prediction: Prediction
}

type Status = 'idle' | 'loading' | 'success' | 'error'

const todayWeekday = () => (new Date().getDay() + 6) % 7 // JS Sunday = 0 -> model Monday = 0

const DEFAULT_FORM: FormState = {
  title: '', category: '', durationText: '10:00', subscribers: 100_000, subscribersText: '100K',
  weekday: todayWeekday(), days: 30, tags: [], description: '',
}

export const TITLE_MAX = 100
const SAVED_KEY = 'vp.saved.v1'

export function validate(form: FormState, categories: string[]): Errors {
  const e: Errors = {}
  if (!form.title.trim()) e.title = 'Add a title to see your prediction.'
  else if (form.title.length > TITLE_MAX) e.title = `YouTube titles can have at most ${TITLE_MAX} characters.`
  if (!form.category) e.category = 'Choose a category.'
  else if (categories.length && !categories.includes(form.category)) e.category = 'Choose a category from the list.'
  const d = parseDuration(form.durationText)
  if (d === null) e.duration = 'Enter a duration like 12:30 (minutes:seconds).'
  else if (d <= 0) e.duration = 'The video must be at least 1 second long.'
  else if (d > 24 * 3600) e.duration = 'Enter a duration under 24 hours.'
  const s = parseCount(form.subscribersText)
  if (s === null) e.subscribers = 'Enter a number like 2M, 50K or 125000.'
  else if (s > 1e9) e.subscribers = 'Enter at most 1B subscribers.'
  if (!Number.isInteger(form.days) || form.days < 1 || form.days > 7300) e.days = 'Enter between 1 and 7,300 days.'
  if (form.description.length > 5000) e.description = 'YouTube descriptions can have at most 5,000 characters.'
  return e
}

export function toRequest(form: FormState): PredictRequest {
  return {
    title: form.title,
    category: form.category,
    duration_seconds: parseDuration(form.durationText) ?? 0,
    subscribers: form.subscribers,
    days_after_upload: form.days,
    upload_weekday: form.weekday,
    upload_month: impliedMonth(form.days),
    n_tags: form.tags.length,
    description: form.description,
  }
}

interface PredictorState {
  form: FormState
  update: (patch: Partial<FormState>) => void
  errors: Errors
  showErrors: boolean
  status: Status
  errorMessage: string | null
  prediction: Prediction | null
  predictedForm: FormState | null
  hasPredicted: boolean
  stale: boolean
  submit: () => boolean
  retry: () => void
  loadExample: (ex: Example) => void
  example: Example | null
  saved: SavedVersion[]
  save: () => void
  removeSaved: (id: string) => void
  restore: (v: SavedVersion) => void
  setCategories: (c: string[]) => void
}

const Ctx = createContext<PredictorState | null>(null)

export function PredictorProvider({ children }: { children: ReactNode }) {
  const [form, setForm] = useState<FormState>(DEFAULT_FORM)
  const [categories, setCategories] = useState<string[]>([])
  const [showErrors, setShowErrors] = useState(false)
  const [status, setStatus] = useState<Status>('idle')
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [predictedForm, setPredictedForm] = useState<FormState | null>(null)
  const [hasPredicted, setHasPredicted] = useState(false)
  const [example, setExample] = useState<Example | null>(null)
  const [saved, setSaved] = useState<SavedVersion[]>(() => {
    try { return JSON.parse(localStorage.getItem(SAVED_KEY) ?? '[]') } catch { return [] }
  })
  const abortRef = useRef<AbortController | null>(null)
  const errors = useMemo(() => validate(form, categories), [form, categories])

  useEffect(() => {
    try { localStorage.setItem(SAVED_KEY, JSON.stringify(saved)) } catch { /* private mode */ }
  }, [saved])

  const run = useCallback((f: FormState) => {
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setStatus('loading')
    api.predict(toRequest(f), ctrl.signal)
      .then((p) => {
        if (ctrl.signal.aborted) return
        setPrediction(p)
        setPredictedForm(f)
        setHasPredicted(true)
        setStatus('success')
        setErrorMessage(null)
      })
      .catch((e) => {
        if ((e as Error).name === 'AbortError' || ctrl.signal.aborted) return
        setStatus('error')
        setErrorMessage(e instanceof ApiError && e.status === 422 ? e.message : null)
      })
  }, [])

  const update = useCallback((patch: Partial<FormState>) => {
    setForm((f) => ({ ...f, ...patch }))
    setExample(null)
  }, [])

  // after the first prediction, update automatically 400ms after each change
  useEffect(() => {
    if (!hasPredicted || form === predictedForm) return
    if (Object.keys(errors).length) return
    const t = setTimeout(() => run(form), 400)
    return () => clearTimeout(t)
  }, [form, errors, hasPredicted, predictedForm, run])

  const submit = useCallback(() => {
    setShowErrors(true)
    if (Object.keys(validate(form, categories)).length) return false
    run(form)
    return true
  }, [form, categories, run])

  const retry = useCallback(() => run(form), [form, run])

  const loadExample = useCallback((ex: Example) => {
    const f: FormState = {
      title: ex.title, category: ex.category, durationText: formatDuration(ex.duration_seconds),
      subscribers: ex.subscribers, subscribersText: compactInput(ex.subscribers), weekday: ex.upload_weekday,
      days: ex.days_after_upload, tags: ex.tags, description: ex.description,
    }
    setForm(f)
    setExample(ex)
    setShowErrors(false)
    run(f)
  }, [run])

  const save = useCallback(() => {
    if (!prediction || !predictedForm) return
    setSaved((s) => [...s, { id: crypto.randomUUID?.() ?? String(Date.now()), savedAt: Date.now(), form: predictedForm, prediction }].slice(-3))
  }, [prediction, predictedForm])

  const removeSaved = useCallback((id: string) => setSaved((s) => s.filter((v) => v.id !== id)), [])
  const restore = useCallback((v: SavedVersion) => {
    setForm(v.form)
    setExample(null)
    run(v.form)
  }, [run])

  const stale = hasPredicted && form !== predictedForm

  const value: PredictorState = {
    form, update, errors, showErrors, status, errorMessage, prediction, predictedForm, hasPredicted, stale,
    submit, retry, loadExample, example, saved, save, removeSaved, restore, setCategories,
  }
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

/** 2000000 -> "2M", 2650000 -> "2.65M", 125000 -> "125K" for the subscribers text field. */
export function compactInput(n: number): string {
  for (const [lim, s] of [[1e9, 'B'], [1e6, 'M'], [1e3, 'K']] as const) {
    if (n >= lim && Number.isInteger(Math.round((n / lim) * 100) / 100 * lim) && Math.round((n / lim) * 100) / 100 * lim === n) {
      return `${+(n / lim).toFixed(2)}${s}`
    }
  }
  return Math.round(n).toLocaleString('en-US')
}

export function usePredictor(): PredictorState {
  const c = useContext(Ctx)
  if (!c) throw new Error('usePredictor outside PredictorProvider')
  return c
}
