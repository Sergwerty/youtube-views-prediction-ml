/** Original mark: three rising bars and a red forecast bar. */
export function LogoMark({ className = 'h-8 w-8' }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <rect x="3" y="17" width="5" height="11" rx="1.5" fill="#AAAAAA" />
      <rect x="10.5" y="12" width="5" height="16" rx="1.5" fill="#AAAAAA" />
      <rect x="18" y="8" width="5" height="20" rx="1.5" fill="#FFFFFF" />
      <rect x="25.5" y="3" width="4" height="25" rx="2" fill="#FF0033" />
    </svg>
  )
}

export default function Logo() {
  return (
    <span className="flex items-center gap-2.5">
      <LogoMark />
      <span className="text-[19px] font-semibold leading-none tracking-tight" style={{ fontStretch: '88%' }}>
        Views Predictor
      </span>
    </span>
  )
}
