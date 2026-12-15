import { BarChart3, BookOpen, PlayCircle } from 'lucide-react'
import { Link, NavLink } from 'react-router-dom'
import Logo from './Logo'

const NAV = [
  { to: '/', label: 'Test your video', icon: PlayCircle },
  { to: '/how-it-works', label: 'How it works', icon: BookOpen },
  { to: '/explore', label: 'Explore data', icon: BarChart3 },
]

export default function Header() {
  return (
    <header className="z-30 bg-page md:sticky md:top-0">
      <div className="mx-auto flex max-w-[1280px] flex-col gap-1 px-4 pt-3 md:h-16 md:flex-row md:items-center md:justify-between md:px-6 md:pt-0 lg:px-8">
        <Link to="/" className="self-start rounded-md py-1 md:self-auto" aria-label="Views Predictor, home">
          <Logo />
        </Link>
        <nav aria-label="Main" className="-mx-1 overflow-x-auto">
          <ul className="flex gap-1 md:gap-2">
            {NAV.map(({ to, label, icon: Icon }) => (
              <li key={to} className="shrink-0">
                <NavLink
                  to={to}
                  end
                  className={({ isActive }) =>
                    `relative flex h-12 items-center gap-2 rounded-md px-2.5 text-[15px] font-medium transition-colors md:px-3 md:text-base ${
                      isActive ? 'text-fg after:absolute after:inset-x-2.5 after:bottom-0 after:h-[3px] after:rounded-full after:bg-accent' : 'text-muted hover:text-fg'
                    }`
                  }
                >
                  <Icon className="hidden h-[18px] w-[18px] sm:block" aria-hidden="true" strokeWidth={2} />
                  {label}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
      </div>
      <div className="h-px bg-line" />
    </header>
  )
}
