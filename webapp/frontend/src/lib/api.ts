export type Direction = 'raises' | 'lowers' | 'neutral' | 'unused'

export interface Factor {
  feature: string
  label: string
  text: string
  direction: Direction
  value: string
  contribution: number
  effect: number
  coefficient: number
  scaled_value: number | null
  used: boolean
}

export interface Explanation {
  target: 'views' | 'popularity'
  scale: string
  effect_unit: string
  intercept: number
  factors: Factor[]
}

export interface Prediction {
  views: number
  low: number
  high: number
  views_per_day: number
  days_after_upload: number
  log_views: number
  typical_error_log: number
  range_factor: number
  popularity: { probability: number; threshold: number; is_popular: boolean; cutoff_views_per_day: number }
  share_below_per_day: number
  upload: { weekday: string; month: string }
  features: Record<string, number | string>
  explanations: { views: Explanation; popularity: Explanation }
  warnings: { field: string; text: string }[]
}

export interface PredictRequest {
  title: string
  category: string
  duration_seconds: number
  subscribers: number
  days_after_upload: number
  upload_weekday: number
  upload_month: number
  n_tags: number
  description: string
}

export interface Example {
  id: string
  source: string
  title: string
  category: string
  duration_seconds: number
  subscribers: number
  days_after_upload: number
  upload_weekday: number
  tags: string[]
  description: string
  actual: { views: number; days_after_upload: number; channel: string } | null
}

export type Row = Record<string, string | number | null>

export interface Results {
  dataset: {
    raw_videos: number; videos: number; channels: number; categories: number; removed_in_cleaning: number
    scrape_dates: string[]; first_publish: string; last_publish: string; median_views: number; max_views: number
    median_subscribers: number; share_published_2026: number; n_features: number
    splits: { split: string; videos: number; channels: number; popular_share: number }[]
    channel_explains_share: number
  }
  model: {
    categories: string[]; rare_categories: string[]; decision_threshold: number
    popular_threshold_views_per_day: number; typical_error_log: number; range_factor: number
    training_videos: number; training_channels: number; lasso_alpha: number; logreg_C: number
    lasso_coefficients: { name: string; label: string; coefficient: number }[]
    logreg_coefficients: { name: string; label: string; coefficient: number }[]
    lasso_zero_coefficients: number
    views_per_day_histogram: { log10_edges: number[]; counts: number[]; total: number }
  }
  regression: { chosen: string; rows: Row[] }
  classification: { chosen: string; rows: Row[] }
  final_test: Row[]
  robustness: Row[]
  test_errors_by_channel: { channel: string; mean_residual_log: number; videos: number }[]
  examples: Example[]
}

export interface VideoRow {
  id: string; title: string; channel: string; category: string; views: number; views_per_day: number
  subscribers: number | null; duration_min: number; age_days: number; published: string; split: string
}

export interface ExploreData { total: number; count: number; categories: string[]; rows: VideoRow[] }

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(url, init)
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e
    throw new ApiError(0, 'network')
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch { /* keep status text */ }
    throw new ApiError(res.status, detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  predict: (body: PredictRequest, signal?: AbortSignal) =>
    request<Prediction>('/api/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
    }),
  results: () => request<Results>('/api/results'),
  explore: () => request<ExploreData>('/api/explore'),
}
