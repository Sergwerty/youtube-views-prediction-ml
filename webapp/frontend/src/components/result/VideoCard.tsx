import {
  Car, Clapperboard, Film, Gamepad2, GraduationCap, HandHeart, Laugh, Microscope, Music, Newspaper, PawPrint,
  Plane, Scissors, Trophy, UserRound, Users, Video, type LucideIcon,
} from 'lucide-react'
import { compact, formatDuration, plural } from '../../lib/format'

export const CATEGORY_ICONS: Record<string, LucideIcon> = {
  'Autos & Vehicles': Car, Comedy: Laugh, Education: GraduationCap, Entertainment: Clapperboard,
  'Film & Animation': Film, Gaming: Gamepad2, 'Howto & Style': Scissors, Music, 'News & Politics': Newspaper,
  'Nonprofits & Activism': HandHeart, 'People & Blogs': Users, 'Pets & Animals': PawPrint,
  'Science & Technology': Microscope, Sports: Trophy, 'Travel & Events': Plane,
}

interface Props {
  title: string
  category: string
  durationSeconds: number | null
  subscribers: number | null
  days: number
  views: number | null
  loading?: boolean
}

/** The visitor's video as a feed card, with the predicted views where the view count normally goes. */
export default function VideoCard({ title, category, durationSeconds, subscribers, days, views, loading }: Props) {
  const Icon = CATEGORY_ICONS[category] ?? Video
  const words = title.trim()
  return (
    <article aria-label="Preview of your video" className="grid gap-3 sm:grid-cols-[minmax(0,42%)_1fr] sm:gap-4">
      <div className="relative aspect-video overflow-hidden rounded-xl bg-field">
        <div className="absolute inset-0 flex flex-col justify-between p-[6%]">
          <Icon className="h-6 w-6 text-muted" aria-hidden="true" strokeWidth={1.75} />
          <p className={`line-clamp-3 pr-10 text-[clamp(17px,2.1vw,24px)] font-bold uppercase leading-[1.05] tracking-tight ${words ? 'text-fg' : 'text-muted/60'}`}
            style={{ fontStretch: '78%' }} aria-hidden="true">
            {words || 'Your title here'}
          </p>
        </div>
        {durationSeconds ? (
          <span className="absolute bottom-2 right-2 rounded-md bg-page/85 px-1.5 py-0.5 text-[13px] font-semibold tnum">
            {formatDuration(durationSeconds)}
          </span>
        ) : null}
      </div>
      <div className="flex min-w-0 gap-3">
        <span className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-line" aria-hidden="true">
          <UserRound className="h-5 w-5 text-muted" />
        </span>
        <div className="min-w-0">
          <h3 className={`line-clamp-2 text-lg font-semibold leading-snug ${words ? 'text-fg' : 'text-muted'}`}>
            {words || 'Your title will appear here'}
          </h3>
          <p className="mt-1 text-[15px] text-muted">
            Your channel{subscribers !== null ? ` · ${compact(subscribers)} subscribers` : ''}
          </p>
          <p className="text-[15px] text-muted tnum">
            <span className={`font-semibold ${views !== null ? 'text-fg' : ''} ${loading ? 'opacity-60' : ''}`}>
              {views !== null ? `${compact(views)} views` : '– views'}
            </span>
            {`, ${plural(days, 'day')} after upload`}
          </p>
          {views !== null && <p className="mt-1 text-sm text-muted">Views are predicted by the model.</p>}
        </div>
      </div>
    </article>
  )
}
